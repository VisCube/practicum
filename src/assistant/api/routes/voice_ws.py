"""Голосовой канал стенда: одно WebSocket-соединение на звонок.

Протокол:
  клиент → сервер: binary lpcm16 16 кГц + JSON-события
                   (start / speech_start / utterance_end / abort / barge /
                    text / config / stop / ping)
  сервер → клиент: ready / state / asr / reply / barge_ack / turn_done / ended / error / pong

Роут тонкий: вся логика хода опирается на те же оркестратор, ASR и TTS из
контейнера, с сериализацией ходов через `store.lock(call_id)`.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import re
import time
from collections.abc import Awaitable, Coroutine
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from assistant.core.models import Audio, CallState, Event, Reply
from assistant.core.voice_session import VoiceSession, VoiceState
from assistant.services.asr.base import AsrError
from assistant.services.asr.cloudru_streaming import CloudRuStreamSession
from assistant.services.tts.base import TtsError
from assistant.templates.phrases import say

from ..dependencies import Container

log = logging.getLogger(__name__)
router = APIRouter(tags=["voice"])

START_TIMEOUT_SEC = 10.0
MIN_UTTERANCE_BYTES = 1600        # 50 мс — короче считаем случайным щелчком

# Активные WS-соединения по call_id: при resume_call_id закрываем полуоткрытый старый сокет
_ACTIVE_CONNECTIONS: dict[str, VoiceConnection] = {}


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _parse_audio_flag(start: dict[str, Any], ws: WebSocket) -> bool:
    if "audio" in start:
        raw = start["audio"]
        return raw if isinstance(raw, bool) else str(raw).lower() != "off"
    return ws.headers.get("x-audio", "on").lower() != "off"


def _parse_speaker(start: dict[str, Any], ws: WebSocket) -> str | None:
    if "tts_speaker" in start:
        return str(start["tts_speaker"] or "").strip() or None
    return (ws.headers.get("x-tts-speaker") or "").strip() or None


class VoiceConnection:
    """Обслуживает одно соединение: читает события, считает ходы, отвечает."""

    def __init__(
        self,
        ws: WebSocket,
        container: Container,
        session: VoiceSession,
        *,
        with_audio: bool = True,
        tts_speaker: str | None = None,
        streaming_tts: bool = False,
    ) -> None:
        self.ws = ws
        self.container = container
        self.session = session
        self.with_audio = with_audio
        self.tts_speaker = tts_speaker
        self.streaming_tts = streaming_tts
        self._send_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._dialog_tasks: set[asyncio.Task[Any]] = set()
        self._turn_task: asyncio.Task[Any] | None = None
        self._pre_asr_task: asyncio.Task[Any] | None = None
        self._asr_stream: CloudRuStreamSession | None = None
        self.closed = False
        # сессию удаляем только когда звонок завершён по существу, а не когда
        # просто оборвался транспорт: иначе переподключение теряет диалог
        self.call_ended = False
        self._short_task: asyncio.Task[Any] | None = None
        self._short_candidate: tuple[str, str, int, int, float, int] | None = None
        self._short_last_check = 0.0
        self._short_epoch = 0
        self._last_timings: dict[str, int] = {}
        self._last_reply_turn: int | None = None

    # ---------- отправка ----------

    async def send(self, payload: dict[str, Any]) -> None:
        if self.closed:
            return
        async with self._send_lock:
            try:
                await self.ws.send_text(_json(payload))
                kind = payload.get("t")
                if kind == "reply":
                    self._last_reply_turn = payload.get("turn")
                    self.container.journal(
                        self.session.call_id, "reply_sent", turn=payload.get("turn"),
                        text=payload.get("text", ""), timings=payload.get("timings") or {},
                        audio=bool(payload.get("audio_b64") or payload.get("audio_stream")),
                    )
                elif kind == "error":
                    self.container.journal(self.session.call_id, "error", turn=self.session.turn,
                                           code=str(payload.get("code", "unknown")))
            except Exception:
                self.closed = True

    async def send_state(self, state: VoiceState) -> None:
        self.session.state = state
        await self.send({"t": "state", "value": str(state)})

    # ---------- сериализация диалога и сборка ответа ----------

    async def _run_dialog(self, coro: Awaitable[Reply]) -> Reply:
        """Выполняет шаг диалога под `store.lock(call_id)`.

        `asyncio.shield` позволяет мгновенно отменить внешний ход при перебивании
        (не ждать LLM и не запускать TTS), но сам лок держится до завершения
        синхронного `agent.handle_message`, чтобы два потока никогда
        не мутировали `Assistant.messages` параллельно.
        """
        store = self.container.orchestrator.store

        dialog_turn = self.session.turn

        async def _locked() -> Reply:
            async with store.lock(self.session.call_id):
                reply = await coro
                self.container.journal(self.session.call_id, "bot_generated", turn=dialog_turn,
                                       text=reply.text, events=[e.model_dump(mode="json") for e in reply.events],
                                       transfer=reply.transfer, end_call=reply.end_call)
                return reply

        task = asyncio.create_task(_locked())
        self._dialog_tasks.add(task)
        task.add_done_callback(self._dialog_tasks.discard)
        return await asyncio.shield(task)

    async def _reply_payload(
        self,
        call_id: str,
        reply: Reply,
        heard: str | None,
        timings: dict[str, int],
        generation: int,
        *,
        is_start: bool = False,
        terminal: bool = False,
        synthesize_audio: bool = True,
    ) -> dict[str, Any] | None:
        """Собирает ответ бота с озвучкой, событиями и карточкой старта."""
        started = time.perf_counter()
        response = await self.container.to_response(
            call_id,
            reply,
            heard=heard,
            with_audio=self.with_audio and synthesize_audio,
            tts_speaker=self.tts_speaker,
            timings=timings,
        )
        # Если звонок уже завершился или переведён на оператора в CRM/сессии,
        # случайный barge во время синтеза прощания не должен терять финальный кадр.
        if not terminal and self.session.is_stale(generation):
            return None
        payload: dict[str, Any] = {
            "t": "reply",
            "call_id": call_id,
            "turn": self.session.turn,
            "text": response.text,
            "audio_b64": response.audio_b64,
            "audio_mime": response.audio_mime,
            "state": str(response.state),
            "events": [ev.model_dump(mode="json") for ev in response.events],
            "transfer": response.transfer,
            "end_call": response.end_call,
            "timings": response.timings or {},
        }
        if is_start:
            payload["init"] = self.container.build_start_init(
                call_id=call_id,
                phone=self.session.phone,
                state=response.state,
                events=response.events,
                timings=response.timings,
            )
        log.debug(
            "ws turn %s ready in %d ms",
            self.session.turn,
            int((time.perf_counter() - started) * 1000),
        )
        return payload

    async def _emit_reply(
        self, reply: Reply, heard: str | None, timings: dict[str, int], generation: int,
        *, turn: int, is_start: bool = False, terminal: bool = False,
        latency_id: int | None = None,
    ) -> bool:
        """Старые клиенты получают WAV, поддерживающие поток — PCM по частям."""
        stream_fn = getattr(self.container.tts, "stream_for_call", None)
        streaming = (
            self.streaming_tts and self.container.settings.cloudru_streaming_tts
            and self.with_audio and bool(reply.text) and callable(stream_fn)
        )
        payload = await self._reply_payload(
            self.session.call_id, reply, heard, timings, generation,
            is_start=is_start, terminal=terminal, synthesize_audio=not streaming,
        )
        if payload is None:
            return False
        payload["turn"] = turn
        if latency_id is not None:
            payload["latency_id"] = latency_id
        if not streaming:
            self._last_timings = payload.get("timings") or {}
            await self.send(payload)
            return True

        stream_id = uuid4().hex
        began = False
        started = time.perf_counter()

        async def send_chunk(chunk: bytes) -> None:
            nonlocal began
            if self.closed or (not terminal and self.session.is_stale(generation)):
                raise asyncio.CancelledError
            if not began:
                timings["tts_first_chunk"] = int((time.perf_counter() - started) * 1000)
                payload["timings"] = dict(timings)
                payload["audio_stream"] = {"id": stream_id, "rate": 24000, "format": "pcm16"}
                await self.send(payload)
                began = True
            await self.send({"t": "tts_chunk", "id": stream_id,
                             "audio": base64.b64encode(chunk).decode("ascii")})
            if self.closed:
                raise asyncio.CancelledError

        try:
            await stream_fn(reply.text, call_id=self.session.call_id,
                            speaker=self.tts_speaker, on_chunk=send_chunk)
        except asyncio.CancelledError:
            raise
        except TtsError:
            log.warning("ws streaming tts failed for call %s", self.session.call_id)
            self.container.journal(self.session.call_id, "tts_error")
            if began:
                await self.send({"t": "tts_done", "id": stream_id, "ok": False})
            else:
                # Без воспроизведённого фрагмента допустим обычный браузерный TTS.
                await self.send(payload)
        else:
            if began:
                await self.send({"t": "tts_done", "id": stream_id, "ok": True})
            else:
                await self.send(payload)
        timings["tts"] = int((time.perf_counter() - started) * 1000)
        self._last_timings = dict(timings)
        return True

    async def _finalize_terminal_reply(self, reply: Reply) -> None:
        """Фиксирует завершение/перевод звонка и гарантированно уведомляет клиент."""
        self.call_ended = True
        self.container.journal(self.session.call_id, "end",
                               reason="transfer" if reply.transfer else "end_call")
        if reply.end_call:
            self.container.delete_call(self.session.call_id)
        await self.send({"t": "ended", "reason": "transfer" if reply.transfer else "end_call"})

    async def handle_start(self, phone: str) -> None:
        await self.send({"t": "ready", "call_id": self.session.call_id,
                         "short_barge_asr": self.container.settings.short_barge_asr})
        generation = self.session.generation
        await self.send_state(VoiceState.thinking)

        started = time.perf_counter()
        try:
            reply = await self._run_dialog(
                self.container.orchestrator.start(self.session.call_id, phone),
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("ws start failed for call %s", self.session.call_id)
            reply = Reply(
                text=say("tech_failure"),
                transfer=True,
                state=CallState.TRANSFERRED,
                events=[Event(type="transfer", payload={"reason": "техническая ошибка"})],
            )
        dialog_ms = int((time.perf_counter() - started) * 1000)
        is_terminal = bool(reply.end_call or reply.transfer)
        if not is_terminal and self.session.is_stale(generation):
            return

        try:
            await self.send_state(VoiceState.speaking)
            emitted = await self._emit_reply(
                reply, None, {"dialog": dialog_ms}, generation, turn=self.session.turn,
                is_start=True, terminal=is_terminal,
            )
            if not emitted:
                return
            await self.send({
                "t": "turn_done",
                "turn": self.session.turn,
                "timings": self._last_timings,
            })
        except asyncio.CancelledError:
            if is_terminal:
                await self._finalize_terminal_reply(reply)
            raise

        if is_terminal:
            await self._finalize_terminal_reply(reply)
            return
        await self.send_state(VoiceState.listening)

    async def handle_resume(self) -> None:
        """Переподключение к живой сессии: приветствие повторять не нужно."""
        await self.send({"t": "ready", "call_id": self.session.call_id, "resumed": True,
                         "short_barge_asr": self.container.settings.short_barge_asr})
        await self.send_state(VoiceState.listening)
        log.info("ws call %s resumed", self.session.call_id)

    async def handle_utterance(
        self,
        text: str | None = None,
        *,
        asr_ms: int | None = None,
        emit_asr: bool = False,
        pcm_override: bytes | None = None,
        stream: CloudRuStreamSession | None = None,
        latency_id: int | None = None,
    ) -> None:
        """Реплика клиента: аудио из буфера (или готовый текст) → ответ бота."""
        pcm = b"" if text is not None else (
            pcm_override if pcm_override is not None else self.session.take_audio()
        )
        if text is None and len(pcm) < MIN_UTTERANCE_BYTES:
            if stream is not None:
                stream.cancel()
            await self.send({
                "t": "error",
                "code": "empty_utterance",
                "detail": "слишком короткая запись",
            })
            await self.send_state(VoiceState.listening)
            return

        generation = self.session.generation
        turn = self.session.begin_turn()
        await self.send_state(VoiceState.thinking)

        heard = text
        timings: dict[str, int] = {}
        if asr_ms is not None:
            timings["asr"] = asr_ms

        if heard is None:
            asr_started = time.perf_counter()
            try:
                heard = await self._recognize(pcm, stream)
            except asyncio.CancelledError:
                raise
            except AsrError as error:
                await self.send({"t": "error", "code": "asr", "detail": str(error)})
                await self.send_state(VoiceState.listening)
                return
            timings["asr"] = int((time.perf_counter() - asr_started) * 1000)
            self.container.journal(self.session.call_id, "user_asr", text=heard or "",
                                   turn=turn, asr_ms=timings["asr"], source="turn")
            if self.session.is_stale(generation):
                return
            if not heard:
                await self.send({"t": "asr", "text": "", "ms": timings["asr"],
                                 "latency_id": latency_id})
                await self.send_state(VoiceState.listening)
                return
            await self.send({"t": "asr", "text": heard, "ms": timings["asr"],
                             "latency_id": latency_id})
        elif emit_asr:
            await self.send({"t": "asr", "text": heard, "ms": timings.get("asr", 0),
                             "latency_id": latency_id})

        if self.session.is_stale(generation):
            return

        dialog_started = time.perf_counter()
        try:
            reply = await self._run_dialog(
                self.container.orchestrator.handle_turn(
                    self.session.call_id,
                    self.session.phone,
                    heard,
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("ws turn failed for call %s", self.session.call_id)
            cur = self.container.orchestrator.store.get(self.session.call_id)
            reply = Reply(
                text=say("tech_unavailable"),
                state=cur.state if cur else CallState.TOPIC,
            )
        timings["dialog"] = int((time.perf_counter() - dialog_started) * 1000)

        is_terminal = bool(reply.end_call or reply.transfer)
        if not is_terminal and self.session.is_stale(generation):
            return

        try:
            await self.send_state(VoiceState.speaking)
            emitted = await self._emit_reply(
                reply, heard, timings, generation, turn=turn, terminal=is_terminal,
                latency_id=latency_id,
            )
            if not emitted:
                return
            await self.send({"t": "turn_done", "turn": turn, "timings": self._last_timings})
        except asyncio.CancelledError:
            if is_terminal:
                await self._finalize_terminal_reply(reply)
            raise

        if is_terminal:
            await self._finalize_terminal_reply(reply)
            return
        await self.send_state(VoiceState.listening)

    async def _recognize(self, pcm: bytes, stream: CloudRuStreamSession | None) -> str:
        if stream is not None:
            try:
                started = time.perf_counter()
                text = await stream.finish()
                log.info("ws ASR source=giga_stream final_wait_ms=%d",
                         int((time.perf_counter() - started) * 1000))
                if self.container.settings.asr_itn and text:
                    from assistant.nlu.itn import numbers_to_digits
                    text = numbers_to_digits(text)
                return text
            except asyncio.CancelledError:
                raise
            except AsrError:
                raise
            except Exception as exc:
                raise AsrError("Cloud.ru ASR: потоковое распознавание недоступно") from exc
        if self.container.settings.cloudru_streaming_asr:
            raise AsrError("Cloud.ru ASR: поток не был создан, повторите фразу")
        log.info("ws ASR source=non_streaming")
        return await self.container.asr.transcribe(Audio(data=pcm, mime="audio/pcm"))

    async def _precheck_concurrent_utterance(
        self, pcm: bytes, stream: CloudRuStreamSession | None = None,
        latency_id: int | None = None,
    ) -> None:
        """Распознаёт вдогонку пришедший звук ДО отмены текущего хода LLM.

        Если это кашель, вздох или шум (ASR вернул пустую строку) — активный ход
        агента НЕ прерывается и спокойно договаривает ответ. Если же клиент
        действительно произнёс поправку — отменяем устаревший ход без повторного ASR.
        """
        if len(pcm) < MIN_UTTERANCE_BYTES:
            if stream is not None:
                stream.cancel()
            return
        asr_started = time.perf_counter()
        try:
            heard = await self._recognize(pcm, stream)
        except asyncio.CancelledError:
            raise
        except AsrError as error:
            log.warning("ws concurrent asr failed for %s: %s", self.session.call_id, error)
            if self.container.settings.cloudru_streaming_asr:
                await self.send({"t": "error", "code": "asr", "detail": str(error)})
            return
        asr_ms = int((time.perf_counter() - asr_started) * 1000)
        self.container.journal(self.session.call_id, "user_asr", text=heard or "",
                               asr_ms=asr_ms, source="precheck")
        if not heard:
            log.debug(
                "ws call %s: ignored empty concurrent noise (%d ms) while turn active",
                self.session.call_id,
                asr_ms,
            )
            return
        self.start_turn(self.handle_utterance(
            text=heard, asr_ms=asr_ms, emit_asr=True, latency_id=latency_id,
        ))

    async def _check_short_barge(self, candidate_id: str, pcm: bytes, turn: int,
                                 generation: int, epoch: int) -> None:
        """Проверка изолирована от основного ASR и не отменяет действующий ход."""
        started = time.perf_counter()
        stream: CloudRuStreamSession | None = None
        try:
            settings = self.container.settings
            if settings.cloudru_streaming_asr:
                if settings.asr_adapter != "cloudru" or settings.asr_sample_rate != 16000:
                    raise AsrError("ASR unavailable")
                stream = CloudRuStreamSession(
                    base=settings.fm_base_url, key=settings.fm_api_key,
                    model=settings.cloudru_streaming_asr_model,
                    timeout=min(settings.speech_timeout or 10.0, 3.0),
                )
                stream.feed(pcm)
                heard = await asyncio.wait_for(self._recognize(pcm, stream), timeout=3.0)
            else:
                heard = await asyncio.wait_for(self._recognize(pcm, None), timeout=3.0)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning("short barge ASR unavailable")
            await self.send({"t": "short_barge_result", "id": candidate_id, "accepted": False})
            return
        finally:
            if stream is not None:
                stream.cancel()
        # Одни поддакивания не прерывают; другие осмысленные реплики передаём агенту.
        normalized = re.sub(r"^[\s.,!?…—-]+|[\s.,!?…—-]+$", "", heard.casefold())
        words = re.findall(r"[а-яёa-z0-9]+", normalized)
        accepted = bool(words) and not all(word in {"ага", "угу"} for word in words)
        if (self.closed or self.call_ended or self.session.is_stale(generation)
                or self._short_epoch != epoch or self.session.turn != turn
                or self._last_reply_turn != turn):
            return
        if accepted:
            elapsed = int((time.perf_counter() - started) * 1000)
            self._short_candidate = (candidate_id, normalized, turn, generation,
                                     time.monotonic(), elapsed)
        await self.send({"t": "short_barge_result", "id": candidate_id, "accepted": accepted})

    def _invalidate_short_barge(self) -> None:
        self._short_epoch += 1
        self._short_candidate = None
        if self._short_task and not self._short_task.done():
            self._short_task.cancel()
        self._short_task = None

    # ---------- разбор входящих ----------

    def spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _drop_asr_stream(self) -> None:
        if self._asr_stream is not None:
            self._asr_stream.cancel()
            self._asr_stream = None

    def _start_asr_stream(self) -> None:
        self._drop_asr_stream()
        settings = self.container.settings
        if not settings.cloudru_streaming_asr or settings.asr_adapter != "cloudru":
            return
        if settings.asr_sample_rate != 16000:
            log.warning("ws streaming ASR requires 16000 Hz")
            return
        try:
            self._asr_stream = CloudRuStreamSession(
                base=settings.fm_base_url,
                key=settings.fm_api_key,
                model=settings.cloudru_streaming_asr_model,
                timeout=settings.speech_timeout or 10.0,
            )
        except AsrError:
            log.warning("ws streaming ASR unavailable")

    def _cancel_pre_asr(self) -> None:
        if self._pre_asr_task and not self._pre_asr_task.done():
            self._pre_asr_task.cancel()
        self._pre_asr_task = None

    def _cancel_turn(self) -> None:
        self._cancel_pre_asr()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        self._turn_task = None

    def start_turn(self, coro: Coroutine[Any, Any, None]) -> None:
        """Новый ход диалога. Незавершённый прежний отменяем: пользователь
        уже говорит следующую реплику, отвечать на прошлую поздно."""
        if self._turn_task and not self._turn_task.done():
            self.session.barge()
            self._turn_task.cancel()
        self._turn_task = self.spawn(coro)

    async def handle_event(self, event: dict[str, Any]) -> bool:
        """Обрабатывает JSON-событие. False — соединение пора закрывать."""
        kind = str(event.get("t", ""))
        if kind == "short_barge_check" and self.container.settings.short_barge_asr:
            now = time.monotonic()
            candidate_id, audio, turn = event.get("id"), event.get("audio"), event.get("turn")
            if (not isinstance(candidate_id, str)
                    or not re.fullmatch(r"[0-9a-f]{1,32}", candidate_id)
                    or type(turn) is not int or turn != self.session.turn
                    or turn != self._last_reply_turn or self.call_ended
                    or not isinstance(audio, str) or len(audio) > 175000
                    or now - self._short_last_check < 0.25):
                return True
            try:
                pcm = base64.b64decode(audio, validate=True)
            except (binascii.Error, ValueError):
                return True
            if not 3200 <= len(pcm) <= 128000 or len(pcm) % 2:
                return True
            self._invalidate_short_barge()
            self._short_last_check = now
            self._short_task = self.spawn(self._check_short_barge(
                candidate_id, pcm, turn, self.session.generation, self._short_epoch,
            ))
            return True
        if kind == "short_barge_commit" and self.container.settings.short_barge_asr:
            candidate, self._short_candidate = self._short_candidate, None
            if candidate is None:
                return True
            cid, text, turn, generation, started, elapsed = candidate
            if (event.get("id") != cid or time.monotonic() - started > 2
                    or self.closed or self.call_ended or self.session.is_stale(generation)
                    or turn != self.session.turn or turn != self._last_reply_turn):
                return True
            self.container.journal(self.session.call_id, "barge", turn=turn,
                                   candidate_reply_turn=turn, candidate_basis="short_asr")
            self.session.barge()
            self._cancel_turn()
            self.session.drop_audio()
            self._drop_asr_stream()
            await self.send({"t": "short_barge_committed", "id": cid, "turn": turn})
            self.start_turn(self.handle_utterance(text=text, asr_ms=elapsed, emit_asr=True))
            return True
        if kind == "barge":
            self._invalidate_short_barge()
            played = event.get("played_ms")
            self.container.journal(
                self.session.call_id, "barge", turn=self.session.turn,
                played_ms=played if isinstance(played, int | float) else None,
                candidate_reply_turn=self._last_reply_turn,
                candidate_basis="last_reply_sent_on_connection",
            )
            generation = self.session.barge()
            self._cancel_turn()
            self.session.drop_audio()
            self._drop_asr_stream()
            ack: dict[str, Any] = {
                "t": "barge_ack",
                "turn": self.session.turn,
                "generation": generation,
            }
            if isinstance(event.get("played_ms"), int | float):
                ack["played_ms"] = int(event["played_ms"])
            await self.send(ack)
            return True
        if kind in ("speech_start", "abort"):
            self._invalidate_short_barge()
            if kind == "abort":
                self.container.journal(self.session.call_id, "abort", turn=self.session.turn)
                self._cancel_pre_asr()
            self.session.drop_audio()
            if kind == "speech_start":
                self._start_asr_stream()
            else:
                self._drop_asr_stream()
            return True
        if kind == "config":
            if "audio" in event:
                raw = event["audio"]
                self.with_audio = raw if isinstance(raw, bool) else str(raw).lower() != "off"
            if "tts_speaker" in event:
                self.tts_speaker = str(event["tts_speaker"] or "").strip() or None
            return True
        if kind == "ping":
            await self.send({"t": "pong"})
            return True
        if kind == "utterance_end":
            raw_latency_id = event.get("latency_id")
            latency_id = (
                raw_latency_id
                if type(raw_latency_id) is int and 0 <= raw_latency_id < 2**53
                else None
            )
            stream, self._asr_stream = self._asr_stream, None
            if self._turn_task and not self._turn_task.done():
                pcm = self.session.take_audio()
                self._cancel_pre_asr()
                self._pre_asr_task = self.spawn(
                    self._precheck_concurrent_utterance(pcm, stream, latency_id)
                )
                if stream is not None:
                    self._pre_asr_task.add_done_callback(lambda _: stream.cancel())
            elif stream is not None:
                pcm = self.session.take_audio()
                self.start_turn(self.handle_utterance(
                    pcm_override=pcm, stream=stream, latency_id=latency_id,
                ))
                if self._turn_task is not None:
                    self._turn_task.add_done_callback(lambda _: stream.cancel())
            else:
                self.start_turn(self.handle_utterance(latency_id=latency_id))
            return True
        if kind == "text":
            self._invalidate_short_barge()
            self._drop_asr_stream()
            self._cancel_pre_asr()
            self.session.drop_audio()
            value = str(event.get("text", "")).strip()
            if value:
                self.container.journal(self.session.call_id, "user_text", text=value)
                self.start_turn(self.handle_utterance(text=value))
            return True
        if kind == "stop":
            self.container.journal(self.session.call_id, "end", reason="stop")
            self.call_ended = True
            return False
        log.debug("ws unknown event: %s", kind)
        return True

    async def close(self) -> None:
        self.closed = True
        self._drop_asr_stream()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._dialog_tasks:
            await asyncio.gather(*self._dialog_tasks, return_exceptions=True)
        if self.call_ended:
            self.container.delete_call(self.session.call_id)


@router.websocket("/ws/call")
async def voice_call(ws: WebSocket) -> None:
    """Голосовой канал звонка: аудио и события в одном соединении."""
    container: Container = ws.app.state.container
    await ws.accept()

    try:
        first = await asyncio.wait_for(ws.receive_text(), timeout=START_TIMEOUT_SEC)
        start = json.loads(first)
    except (TimeoutError, WebSocketDisconnect, json.JSONDecodeError):
        await ws.close(code=1008)
        return
    if not isinstance(start, dict) or start.get("t") != "start":
        err = {"t": "error", "code": "protocol", "detail": "первый кадр — start"}
        await ws.send_text(_json(err))
        await ws.close(code=1008)
        return

    call_id = str(start.get("call_id") or uuid4().hex[:12])
    phone = str(start.get("phone", ""))
    resume_id = str(start.get("resume_call_id") or "")
    resuming = bool(resume_id) and container.orchestrator.store.get(resume_id) is not None
    if resuming:
        call_id = resume_id

    # Если старый WS того же звонка ещё висит полуоткрытым — гасим его без удаления сессии
    previous = _ACTIVE_CONNECTIONS.pop(call_id, None)
    if previous is not None and not previous.closed:
        previous.call_ended = False
        await previous.close()

    session = VoiceSession(
        call_id=call_id,
        phone=phone,
        sample_rate=container.settings.asr_sample_rate,
    )
    connection = VoiceConnection(
        ws,
        container,
        session,
        with_audio=_parse_audio_flag(start, ws),
        tts_speaker=_parse_speaker(start, ws),
        streaming_tts=start.get("tts_stream") is True,
    )
    _ACTIVE_CONNECTIONS[call_id] = connection
    if resuming:
        container.journal(call_id, "resume")
    else:
        container.journal(call_id, "start", phone=phone, channel="ws")
    ui = str(start.get("ui") or "?")
    log.info("ws call %s started | клиент стенда: %s", call_id, ui)

    if resuming:
        connection.spawn(connection.handle_resume())
    else:
        connection._turn_task = connection.spawn(connection.handle_start(phone))
    try:
        while not connection.closed:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if (payload := message.get("bytes")) is not None:
                before = session.pending_bytes
                if not session.append(payload):
                    log.debug("ws call %s: utterance truncated", call_id)
                accepted = session.pending_bytes - before
                if connection._asr_stream is not None and accepted > 0:
                    connection._asr_stream.feed(payload[:accepted])
                continue
            raw = message.get("text")
            if raw is None:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if not await connection.handle_event(event):
                break
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("ws call %s failed", call_id)
    finally:
        if _ACTIVE_CONNECTIONS.get(call_id) is connection:
            _ACTIVE_CONNECTIONS.pop(call_id, None)
            if not connection.call_ended:
                container.journal(call_id, "disconnect")
        await connection.close()
        log.info("ws call %s closed", call_id)
