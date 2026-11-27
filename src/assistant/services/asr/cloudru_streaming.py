"""Experimental Cloud.ru realtime ASR, one isolated WebSocket per utterance.

The transport and event names follow the supplied GigaASR probe. A failed stream
raises an error; it never changes the selected recognizer.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import wave
from urllib.parse import quote, urlsplit, urlunsplit

from assistant.core.models import Audio
from assistant.services.asr.base import AsrError


class Resample16To24:
    """Stateful 16 kHz -> 24 kHz mono PCM16 linear interpolation."""

    def __init__(self) -> None:
        self.previous: int | None = None
        self.position = 0
        self.index = 0
        self.trailing = b""

    def convert(self, pcm: bytes) -> bytes:
        pcm = self.trailing + pcm
        self.trailing = pcm[len(pcm) & ~1 :]
        pcm = pcm[: len(pcm) & ~1]
        samples = struct.iter_unpack("<h", pcm)
        out = bytearray()
        for (value,) in samples:
            if self.previous is None:
                self.previous = value
                continue
            left = self.index * 3
            right = left + 3
            while self.position < right:
                fraction = self.position - left
                mixed = (self.previous * (3 - fraction) + value * fraction) // 3
                out.extend(struct.pack("<h", mixed))
                self.position += 2
            self.previous = value
            self.index += 1
        return bytes(out)


def realtime_url(base: str, model: str) -> str:
    parsed = urlsplit(base)
    if (
        parsed.scheme not in ("https", "wss")
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
    ):
        raise AsrError("Cloud.ru realtime: некорректный базовый URL")
    return urlunsplit(
        (
            "wss",
            parsed.netloc,
            parsed.path.rstrip("/") + "/realtime",
            "model=" + quote(model, safe="/"),
            "",
        )
    )


class CloudRuStreamSession:
    """Non-blocking bounded producer, single consumer; no transcript logging."""

    def __init__(self, *, base: str, key: str, model: str, timeout: float) -> None:
        model = model.strip()
        if not model:
            raise AsrError("Cloud.ru realtime: не задана модель")
        self.url = realtime_url(base, model)
        if not key:
            raise AsrError("Cloud.ru realtime: не задан FM_API_KEY")
        self.key = key
        self.model = model
        self.timeout = timeout
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2048)
        self.error = False
        self.result: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self.task = asyncio.create_task(self._run())
        self.task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[str]) -> None:
        # Cleanup runs after delivering the result. Never leave an exception unobserved.
        if task.cancelled():
            if not self.result.done():
                self.result.cancel()
            return
        error = task.exception()
        if not self.result.done():
            # A failure while closing the socket must not discard a completed result.
            self.error = error is not None
            # Do not put an unobserved exception on a future for an aborted utterance.
            self.result.set_result("")

    def feed(self, pcm: bytes) -> None:
        if not pcm or self.error or self.task.done():
            return
        try:
            self.queue.put_nowait(pcm)
        except asyncio.QueueFull:
            self.error = True
            self.task.cancel()

    def cancel(self) -> None:
        # Once the final text is delivered, allow bounded graceful socket cleanup.
        if not self.result.done():
            self.task.cancel()

    async def finish(self) -> str:
        if self.error:
            raise AsrError("Cloud.ru realtime: очередь аудио переполнена")
        try:
            self.queue.put_nowait(None)
            result = await asyncio.wait_for(asyncio.shield(self.result), timeout=self.timeout)
            if self.error:
                raise AsrError("Cloud.ru realtime: распознавание недоступно")
            return result
        except asyncio.CancelledError:
            self.task.cancel()
            raise
        except Exception as exc:
            self.task.cancel()
            # Provider error messages may contain sensitive details; don't expose them.
            raise AsrError("Cloud.ru realtime: распознавание недоступно") from exc

    async def _run(self) -> str:
        from websockets.asyncio.client import connect

        converter = Resample16To24()
        async with connect(
            self.url,
            additional_headers={
                "Authorization": "Bearer " + self.key,
                "OpenAI-Beta": "realtime=v1",
            },
            subprotocols=["realtime"],
            open_timeout=self.timeout,
            close_timeout=2,
            max_size=1_048_576,
        ) as ws:

            async def event() -> dict:
                obj = json.loads(await ws.recv())
                if not isinstance(obj, dict):
                    raise ValueError("invalid event")
                if obj.get("type") == "error":
                    raise ValueError("provider error")
                return obj

            async def wait_kind(kinds: set[str]) -> dict:
                async def wait() -> dict:
                    while True:
                        item = await event()
                        if item.get("type") in kinds:
                            return item

                return await asyncio.wait_for(wait(), timeout=self.timeout)

            created = await wait_kind({"session.created", "transcription_session.created"})
            kind = created.get("type")
            config = {
                "input_audio_format": "pcm16",
                "input_audio_transcription": {"model": self.model, "language": "ru"},
                "turn_detection": None,
            }
            await ws.send(
                json.dumps(
                    {
                        "type": "session.update"
                        if kind == "session.created"
                        else "transcription_session.update",
                        "session": config,
                    }
                )
            )
            await wait_kind({"session.updated", "transcription_session.updated"})

            async def sender() -> None:
                while True:
                    frame = await self.queue.get()
                    if frame is None:
                        # Match the probe: 400 ms silence before committing.
                        frame = b"\x00" * (16000 * 2 * 400 // 1000)
                        tail = converter.convert(frame)
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(tail).decode(),
                                }
                            )
                        )
                        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                        return
                    payload = converter.convert(frame)
                    if payload:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(payload).decode(),
                                }
                            )
                        )

            async def receiver() -> str:
                deltas: list[str] = []
                while True:
                    item = await event()
                    kind = item.get("type")
                    if kind == "input_audio_buffer.committed":
                        continue
                    elif kind == "conversation.item.input_audio_transcription.delta":
                        deltas.append(str(item.get("delta") or ""))
                    elif kind == "conversation.item.input_audio_transcription.completed":
                        # The probe also accepts the accumulated deltas as the final text.
                        return str(item.get("transcript") or "".join(deltas)).strip()
                    elif kind == "conversation.item.input_audio_transcription.failed":
                        raise ValueError("transcription failed")

            send_task = asyncio.create_task(sender())
            recv_task = asyncio.create_task(receiver())
            try:
                # If either side fails, stop the other. A completed transcript before
                # sender finishes is not a valid final result for this utterance.
                done, _ = await asyncio.wait(
                    {send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if recv_task in done and not send_task.done():
                    raise ValueError("premature final transcription")
                await send_task
                text = await recv_task
                if not self.result.done():
                    self.result.set_result(text)
                return text
            finally:
                for task in (send_task, recv_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(send_task, recv_task, return_exceptions=True)


class CloudRuStreamingAsr:
    """GigaASR adapter for non-streaming callers such as the debug ASR probe.

    The voice WebSocket creates a session at speech_start; HTTP callers already
    have the whole recording, which is submitted over the same realtime API.
    """

    def __init__(self, *, base: str, key: str, model: str, timeout: float, use_itn: bool) -> None:
        self.base = base
        self.key = key
        self.model = model
        self.timeout = timeout
        self.use_itn = use_itn

    async def transcribe(self, audio: Audio) -> str:
        if audio.empty:
            return ""
        mime = audio.mime.split(";", 1)[0].strip().lower()
        if mime in {"audio/pcm", "application/octet-stream"}:
            pcm = audio.data
        elif mime in {"audio/wav", "audio/wave", "audio/x-wav"}:
            try:
                with wave.open(io.BytesIO(audio.data), "rb") as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                        1,
                        2,
                        16000,
                    ):
                        raise AsrError("Cloud.ru ASR: WAV должен быть PCM16 моно 16000 Гц")
                    pcm = wav.readframes(wav.getnframes())
            except (wave.Error, EOFError) as exc:
                raise AsrError("Cloud.ru ASR: повреждённый WAV") from exc
        else:
            raise AsrError("Cloud.ru ASR: требуется PCM16 или WAV, моно 16000 Гц")
        if len(pcm) % 2:
            raise AsrError("Cloud.ru ASR: повреждённый PCM16")
        if not pcm:
            return ""
        stream = CloudRuStreamSession(
            base=self.base, key=self.key, model=self.model, timeout=self.timeout
        )
        try:
            for i in range(0, len(pcm), 32000):
                stream.feed(pcm[i : i + 32000])
            text = await stream.finish()
        finally:
            stream.cancel()
        if self.use_itn and text:
            from assistant.nlu.itn import numbers_to_digits

            text = numbers_to_digits(text)
        return text
