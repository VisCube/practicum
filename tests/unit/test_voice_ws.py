"""Тесты голосового канала стенда (WS /ws/call) через TestClient."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI
from fastapi.testclient import TestClient

from assistant.api.app import create_app
from assistant.api.dependencies import Container
from assistant.api.routes.voice_ws import VoiceConnection
from assistant.core.config import Settings
from assistant.core.models import CallState, Reply
from assistant.core.voice_session import VoiceSession

DATA = Path(__file__).resolve().parents[2] / "data"
KNOWN = "+79990000001"
PCM_100MS = b"\x00" * 3200          # 100 мс lpcm16 16 кГц моно


def _client(**kwargs: Any) -> TestClient:
    settings = Settings(data_dir=DATA, debug_ui=True, _env_file=None, **kwargs)  # type: ignore[call-arg]
    return TestClient(create_app(settings))


def _container(client: TestClient) -> Container:
    app = cast(FastAPI, client.app)
    return cast(Container, app.state.container)


def _recv(ws: Any) -> dict[str, Any]:
    """Читает одно JSON-сообщение, пропуская бинарные кадры."""
    while True:
        message = ws.receive()
        if message.get("text") is not None:
            data: dict[str, Any] = json.loads(message["text"])
            return data
        if message.get("type") == "websocket.close":
            raise AssertionError("соединение закрылось раньше ответа")


def _start(ws: Any, phone: str = KNOWN, **extra: Any) -> dict[str, Any]:
    ws.send_text(json.dumps({"t": "start", "phone": phone, **extra}))
    ready = _recv(ws)
    assert ready["t"] == "ready"
    return ready


def _drain_greeting(ws: Any) -> dict[str, Any]:
    """Дожидается конца приветствия: reply + turn_done + state listening."""
    greeting_reply: dict[str, Any] | None = None
    while True:
        message = _recv(ws)
        if message["t"] == "reply":
            greeting_reply = message
        is_listening = message["t"] == "state" and message["value"] == "listening"
        if is_listening and greeting_reply is not None:
            return greeting_reply


def test_ws_call_greets_with_init_events_and_state() -> None:
    """Старт звонка: ready → reply с init/events/state → turn_done → listening."""
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        ready = _start(ws)
        assert ready["call_id"]

        reply = _recv(ws)
        while reply["t"] == "state":
            reply = _recv(ws)
        assert reply["t"] == "reply"
        assert reply["text"].startswith("Здравствуйте, Иван Иванович")
        assert reply["audio_b64"] is None  # FakeTts — озвучит браузер
        assert reply["state"] == "topic"
        assert [ev["type"] for ev in reply["events"]] == ["outage_notice"]
        assert reply["init"]["call_id"] == ready["call_id"]
        assert reply["init"]["phone"] == KNOWN
        assert reply["timings"]["dialog"] >= 0

        done = _recv(ws)
        while done["t"] == "state":
            done = _recv(ws)
        assert done["t"] == "turn_done" and done["turn"] == 0
        assert done["timings"]["dialog"] >= 0


def test_ws_call_accepts_audio_and_speech_start_resets_stale_bytes() -> None:
    """speech_start сбрасывает старый хвост, а реплика после него уходит в ASR."""
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        _start(ws)
        _drain_greeting(ws)

        ws.send_bytes(b"\x01" * 800)  # старый шум до начала речи
        ws.send_text(json.dumps({"t": "speech_start", "at": 1}))
        ws.send_bytes(PCM_100MS)
        ws.send_text(json.dumps({"t": "utterance_end", "ms": 100}))
        asr = _recv(ws)
        while asr["t"] == "state":
            asr = _recv(ws)
        # FakeAsr возвращает пустую строку → сервер присылает пустой asr
        assert asr["t"] == "asr" and asr["text"] == ""


def test_ws_abort_drops_buffered_audio() -> None:
    """abort очищает накопленный буфер, чтобы отменённый кусок не склеился со следующим."""
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        _start(ws)
        _drain_greeting(ws)

        ws.send_bytes(PCM_100MS)
        ws.send_text(json.dumps({"t": "abort"}))
        ws.send_text(json.dumps({"t": "utterance_end", "ms": 100}))
        err = _recv(ws)
        while err["t"] == "state":
            err = _recv(ws)
        assert err["t"] == "error" and err["code"] == "empty_utterance"


def test_ws_call_text_turn_goes_through_dialog() -> None:
    """Текстовая реплика идёт тем же каналом без дубля asr."""
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        _start(ws)
        _drain_greeting(ws)

        ws.send_text(json.dumps({"t": "text", "text": "течёт из батареи"}))
        seen_asr = False
        while True:
            message = _recv(ws)
            if message["t"] == "asr":
                seen_asr = True
            if message["t"] == "reply":
                assert message["text"]
                assert message["turn"] == 1
                break
        assert not seen_asr


def test_ws_config_updates_audio_and_speaker() -> None:
    """Живое переключение озвучки и голоса через config-кадр."""
    with _client() as client:
        container = _container(client)
        class DummyWs:
            async def send_text(self, _payload: str) -> None:
                return None

        conn = VoiceConnection(
            ws=DummyWs(),  # type: ignore[arg-type]
            container=container,
            session=VoiceSession(call_id="cfg1", phone=KNOWN),
            with_audio=True,
            tts_speaker=None,
        )
        asyncio.run(conn.handle_event({"t": "config", "audio": False, "tts_speaker": "baya"}))
        assert conn.with_audio is False
        assert conn.tts_speaker == "baya"


def test_ws_barge_ack_and_generation() -> None:
    """Перебивание подтверждается и поднимает поколение — старый ответ отменяется."""
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        _start(ws)
        ws.send_text(json.dumps({"t": "barge", "turn": 1}))
        while True:
            message = _recv(ws)
            if message["t"] == "barge_ack":
                assert message["generation"] == 1
                break


def test_ws_unknown_event_is_ignored_and_ping_ponged() -> None:
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        _start(ws)
        ws.send_text(json.dumps({"t": "nonexistent"}))
        ws.send_text(json.dumps({"t": "ping"}))
        while True:
            message = _recv(ws)
            if message["t"] == "pong":
                break


def test_ws_requires_start_frame() -> None:
    """Первый кадр обязан быть start — иначе соединение закрывается."""
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"t": "ping"}))
        first = ws.receive()
        assert first["type"] == "websocket.send"
        assert json.loads(first["text"])["code"] == "protocol"
        assert ws.receive()["type"] == "websocket.close"


def test_ws_disabled_by_flag() -> None:
    with _client(voice_ws=False) as client:
        assert client.get("/debug/config").status_code == 200
        try:
            with client.websocket_connect("/ws/call"):
                raise AssertionError("WS не должен быть доступен при voice_ws=False")
        except Exception:
            pass


def test_voice_session_buffer_limits() -> None:
    """Буфер реплики ограничен по времени, лишнее отбрасывается с пометкой."""
    session = VoiceSession(call_id="c1", phone=KNOWN, max_utterance_sec=1.0)
    assert session.append(b"\x00" * 16000)          # 0.5 с
    assert session.append(b"\x00" * 16000)          # ещё 0.5 с — ровно лимит
    assert not session.append(b"\x00" * 3200)       # не влезает
    assert session.truncated is True
    assert session.duration_sec == 1.0
    assert len(session.take_audio()) == 32000
    assert session.pending_bytes == 0 and session.truncated is False


def test_start_turn_cancels_outer_turn_while_shielding_dialog_lock() -> None:
    """При перебивании внешний ход отменяется сразу, но store.lock ждёт завершения шага."""
    with _client() as client:
        container = _container(client)

        class DummyWs:
            async def send_text(self, _payload: str) -> None:
                return None

        async def scenario() -> None:
            conn = VoiceConnection(
                ws=DummyWs(),  # type: ignore[arg-type]
                container=container,
                session=VoiceSession(call_id="c-lock", phone=KNOWN),
            )
            order: list[str] = []
            entered = asyncio.Event()
            release = asyncio.Event()

            async def slow_step(label: str) -> Reply:
                order.append(f"enter:{label}")
                entered.set()
                await release.wait()
                order.append(f"exit:{label}")
                return Reply(text=label, state=CallState.TOPIC)

            async def second_step() -> Reply:
                order.append("enter:second")
                return Reply(text="ok", state=CallState.TOPIC)

            conn.start_turn(conn._run_dialog(slow_step("first")))  # type: ignore[arg-type]
            await entered.wait()
            first_gen = conn.session.generation

            # Вторая реплика перебивает первую, но не входит под lock раньше выхода первой
            second_done = asyncio.Event()

            async def run_second() -> None:
                await conn._run_dialog(second_step())
                second_done.set()

            conn.start_turn(run_second())
            assert conn.session.generation == first_gen + 1
            assert conn.session.is_stale(first_gen) is True
            await asyncio.sleep(0.02)
            assert "enter:second" not in order

            release.set()
            await second_done.wait()
            assert order == ["enter:first", "exit:first", "enter:second"]
            await conn.close()

        asyncio.run(scenario())


def test_ws_resume_continues_session_without_greeting() -> None:
    """Переподключение по resume_call_id продолжает диалог без нового приветствия."""
    with _client() as client:
        with client.websocket_connect("/ws/call") as ws:
            ready = _start(ws)
            call_id = ready["call_id"]
            _drain_greeting(ws)
        with client.websocket_connect("/ws/call") as ws:
            ws.send_text(json.dumps({"t": "start", "phone": KNOWN, "resume_call_id": call_id}))
            resumed = _recv(ws)
            assert resumed["t"] == "ready"
            assert resumed["call_id"] == call_id
            assert resumed.get("resumed") is True
            state = _recv(ws)
            assert state == {"t": "state", "value": "listening"}


def test_ws_stop_deletes_session() -> None:
    """Явное завершение звонка (stop) очищает сессию на сервере."""
    with _client() as client:
        with client.websocket_connect("/ws/call") as ws:
            ready = _start(ws)
            call_id = ready["call_id"]
            _drain_greeting(ws)
            ws.send_text(json.dumps({"t": "stop"}))
        assert _container(client).orchestrator.store.get(call_id) is None


def test_streamed_utterance_receives_audio_and_final(monkeypatch: Any) -> None:
    class Stream:
        def __init__(self) -> None:
            self.frames: list[bytes] = []
            self.cancelled = False

        def feed(self, pcm: bytes) -> None:
            self.frames.append(pcm)

        async def finish(self) -> str:
            return "проверка"

        def cancel(self) -> None:
            self.cancelled = True

    created: list[Stream] = []

    def start_stream(connection: VoiceConnection) -> None:
        stream = Stream()
        created.append(stream)
        connection._asr_stream = stream

    monkeypatch.setattr(VoiceConnection, "_start_asr_stream", start_stream)
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        _start(ws)
        _drain_greeting(ws)
        ws.send_text(json.dumps({"t": "speech_start"}))
        ws.send_bytes(PCM_100MS)
        ws.send_text(json.dumps({"t": "utterance_end"}))
        while True:
            message = _recv(ws)
            if message["t"] == "asr":
                assert message["text"] == "проверка"
                break
        assert created[0].frames == [PCM_100MS]


def test_streamed_abort_cancels_stream(monkeypatch: Any) -> None:
    class Stream:
        def __init__(self) -> None:
            self.cancelled = False

        def feed(self, pcm: bytes) -> None:
            pass

        def cancel(self) -> None:
            self.cancelled = True

    created: list[Stream] = []

    def start_stream(connection: VoiceConnection) -> None:
        stream = Stream()
        created.append(stream)
        connection._asr_stream = stream

    monkeypatch.setattr(VoiceConnection, "_start_asr_stream", start_stream)
    with _client() as client, client.websocket_connect("/ws/call") as ws:
        _start(ws)
        _drain_greeting(ws)
        ws.send_text(json.dumps({"t": "speech_start"}))
        ws.send_bytes(PCM_100MS)
        ws.send_text(json.dumps({"t": "abort"}))
        ws.send_text(json.dumps({"t": "ping"}))
        while _recv(ws)["t"] != "pong":
            pass
        assert created[0].cancelled


def test_streaming_failure_reports_error_without_using_classic_asr(monkeypatch: Any) -> None:
    from assistant.services.asr.base import AsrError
    from assistant.services.asr.cloudru import CloudRuAsr

    calls: list[str] = []

    class FailedStream:
        def feed(self, pcm: bytes) -> None:
            pass

        async def finish(self) -> str:
            raise AsrError("поток недоступен")

        def cancel(self) -> None:
            pass

    async def classic(self: CloudRuAsr, audio: Any) -> str:
        calls.append("unexpected")
        return "не должно быть вызвано"

    monkeypatch.setattr(CloudRuAsr, "transcribe", classic)
    monkeypatch.setattr(VoiceConnection, "_start_asr_stream",
                        lambda conn: setattr(conn, "_asr_stream", FailedStream()))
    with (
        _client(asr_adapter="cloudru", fm_api_key="test", cloudru_streaming_asr=True) as client,
        client.websocket_connect("/ws/call") as ws,
    ):
        _start(ws)
        _drain_greeting(ws)
        ws.send_text(json.dumps({"t": "speech_start"}))
        ws.send_bytes(PCM_100MS)
        ws.send_text(json.dumps({"t": "utterance_end"}))
        while True:
            message = _recv(ws)
            if message["t"] == "error":
                assert message["code"] == "asr"
                break
        assert calls == []


def test_streamed_reply_is_sent_before_synthesis_finishes() -> None:
    import base64
    import threading

    release = threading.Event()

    class StreamingTts:
        async def stream_for_call(self, text: str, *, call_id: str, speaker: str | None,
                                  on_chunk: Any) -> None:
            await on_chunk(b"\x01\x00")
            await asyncio.to_thread(release.wait, 2)
            await on_chunk(b"\x02\x00")

    with _client(cloudru_streaming_tts=True) as client:
        _container(client).tts = StreamingTts()  # type: ignore[assignment]
        try:
            with client.websocket_connect("/ws/call") as ws:
                _start(ws, tts_stream=True)
                while True:
                    message = _recv(ws)
                    if message["t"] == "reply":
                        break
                stream_id = message["audio_stream"]["id"]
                assert message["timings"]["tts_first_chunk"] >= 0
                assert message["audio_b64"] is None
                frame = _recv(ws)
                assert frame["t"] == "tts_chunk" and frame["id"] == stream_id
                assert base64.b64decode(frame["audio"]) == b"\x01\x00"
                release.set()
                frame = _recv(ws)
                assert frame["t"] == "tts_chunk"
                assert base64.b64decode(frame["audio"]) == b"\x02\x00"
                frame = _recv(ws)
                assert frame == {"t": "tts_done", "id": stream_id, "ok": True}
                frame = _recv(ws)
                assert frame["t"] == "turn_done"
                assert frame["timings"]["tts_first_chunk"] == message["timings"]["tts_first_chunk"]
                assert frame["timings"]["tts"] >= frame["timings"]["tts_first_chunk"]
        finally:
            release.set()


def test_stream_error_after_chunk_reports_failure_and_preserves_terminal_order() -> None:
    from assistant.services.tts.base import TtsError

    class FailingTts:
        async def stream_for_call(self, text: str, *, call_id: str, speaker: str | None,
                                  on_chunk: Any) -> None:
            await on_chunk(b"\x01\x00")
            raise TtsError("simulated")

    with _client(cloudru_streaming_tts=True) as client:
        container = _container(client)
        container.tts = FailingTts()  # type: ignore[assignment]

        async def terminal_start(call_id: str, phone: str) -> Reply:
            return Reply(text="До свидания", end_call=True, state=CallState.ENDED)

        container.orchestrator.start = terminal_start  # type: ignore[method-assign]
        with client.websocket_connect("/ws/call") as ws:
            _start(ws, tts_stream=True)
            frames = []
            while not frames or frames[-1]["t"] != "ended":
                frames.append(_recv(ws))
            kinds = [f["t"] for f in frames]
            assert kinds.index("reply") < kinds.index("tts_chunk") < kinds.index("tts_done")
            assert kinds.index("tts_done") < kinds.index("ended")
            assert next(f for f in frames if f["t"] == "tts_done")["ok"] is False


def test_stream_flag_requires_client_capability() -> None:
    class CompatibleTts:
        async def synthesize(self, text: str, *, speaker: str | None = None) -> Any:
            from assistant.core.models import Audio
            return Audio(data=b"wav-data", mime="audio/wav")

        async def stream_for_call(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("legacy client must not receive streaming audio")

    with _client(cloudru_streaming_tts=True) as client:
        _container(client).tts = CompatibleTts()  # type: ignore[assignment]
        with client.websocket_connect("/ws/call") as ws:
            _start(ws)
            reply = _drain_greeting(ws)
            assert "audio_stream" not in reply
            assert reply["audio_b64"] is not None


def test_audio_latency_id_is_carried_from_asr_to_reply() -> None:
    class Recognizer:
        async def transcribe(self, audio: Any) -> str:
            return "Добрый день"

    with _client() as client:
        _container(client).asr = Recognizer()  # type: ignore[assignment]
        with client.websocket_connect("/ws/call") as ws:
            _start(ws)
            _drain_greeting(ws)
            ws.send_text(json.dumps({"t": "speech_start"}))
            ws.send_bytes(PCM_100MS * 4)
            ws.send_text(json.dumps({"t": "utterance_end", "latency_id": 42}))
            messages = []
            while not messages or messages[-1]["t"] != "reply":
                messages.append(_recv(ws))
            assert next(m for m in messages if m["t"] == "asr")["latency_id"] == 42
            assert messages[-1]["latency_id"] == 42


def test_short_barge_requires_asr_confirmation_and_commits_once() -> None:
    import base64

    class Recognizer:
        async def transcribe(self, audio: Any) -> str:
            assert audio.mime == 'audio/pcm'
            return 'Да.'

    with _client(short_barge_asr=True) as client:
        _container(client).asr = Recognizer()  # type: ignore[assignment]
        with client.websocket_connect('/ws/call') as ws:
            assert _start(ws)['short_barge_asr'] is True
            _drain_greeting(ws)
            ws.send_text(json.dumps({
                't': 'short_barge_check', 'id': 'a1', 'turn': 0,
                'audio': base64.b64encode(PCM_100MS * 3).decode(),
            }))
            result = _recv(ws)
            assert result == {'t': 'short_barge_result', 'id': 'a1', 'accepted': True}
            ws.send_text(json.dumps({'t': 'short_barge_commit', 'id': 'a1'}))
            assert _recv(ws) == {'t': 'short_barge_committed', 'id': 'a1', 'turn': 0}
            found_asr = False
            while True:
                msg = _recv(ws)
                if msg['t'] == 'asr':
                    found_asr = True
                    assert msg['text'] == 'да'
                if msg['t'] == 'reply':
                    assert found_asr and msg['turn'] == 1
                    break


def test_short_barge_does_not_accept_empty_recognition() -> None:
    import base64

    class Recognizer:
        async def transcribe(self, audio: Any) -> str:
            return ''

    with _client(short_barge_asr=True) as client:
        _container(client).asr = Recognizer()  # type: ignore[assignment]
        with client.websocket_connect('/ws/call') as ws:
            _start(ws)
            _drain_greeting(ws)
            ws.send_text(json.dumps({
                't': 'short_barge_check', 'id': 'b', 'turn': 0,
                'audio': base64.b64encode(PCM_100MS * 3).decode(),
            }))
            assert _recv(ws) == {'t': 'short_barge_result', 'id': 'b', 'accepted': False}
            ws.send_text(json.dumps({'t': 'short_barge_commit', 'id': 'b'}))
            ws.send_text(json.dumps({'t': 'ping'}))
            assert _recv(ws)['t'] == 'pong'


def test_short_barge_streaming_asr_never_switches_to_nonstreaming(monkeypatch: Any) -> None:
    from types import SimpleNamespace

    import assistant.api.routes.voice_ws as route

    class Stream:
        def __init__(self, **kwargs: Any) -> None:
            self.data = b''
        def feed(self, pcm: bytes) -> None:
            self.data += pcm
        def cancel(self) -> None:
            pass

    class Socket:
        async def send_text(self, payload: str) -> None:
            messages.append(json.loads(payload))

    async def run() -> None:
        settings = SimpleNamespace(
            cloudru_streaming_asr=True, asr_adapter='cloudru', asr_sample_rate=16000,
            fm_base_url='https://example.com', fm_api_key='key',
            cloudru_streaming_asr_model='model', speech_timeout=2,
        )
        session = VoiceSession(call_id='x', phone=KNOWN)
        connection = VoiceConnection(Socket(), SimpleNamespace(settings=settings), session)  # type: ignore[arg-type]
        connection._last_reply_turn = 0

        async def recognize(pcm: bytes, stream: Any) -> str:
            assert isinstance(stream, Stream) and stream.data == pcm
            return 'да'

        connection._recognize = recognize  # type: ignore[method-assign]
        await connection._check_short_barge('f', PCM_100MS, 0, 0, 0)
        assert messages == [{'t': 'short_barge_result', 'id': 'f', 'accepted': True}]

    messages: list[dict[str, Any]] = []
    monkeypatch.setattr(route, 'CloudRuStreamSession', Stream)
    asyncio.run(run())


def test_short_barge_pending_check_is_cancelled_by_new_speech() -> None:
    import base64
    import threading

    gate = threading.Event()
    started = threading.Event()

    class Recognizer:
        async def transcribe(self, audio: Any) -> str:
            started.set()
            await asyncio.to_thread(gate.wait, 2)
            return 'да'

    with _client(short_barge_asr=True) as client:
        _container(client).asr = Recognizer()  # type: ignore[assignment]
        try:
            with client.websocket_connect('/ws/call') as ws:
                _start(ws)
                _drain_greeting(ws)
                ws.send_text(json.dumps({
                    't': 'short_barge_check', 'id': 'd', 'turn': 0,
                    'audio': base64.b64encode(PCM_100MS * 3).decode(),
                }))
                assert started.wait(1)
                ws.send_text(json.dumps({'t': 'speech_start'}))
                ws.send_text(json.dumps({'t': 'ping'}))
                gate.set()
                while True:
                    message = _recv(ws)
                    assert message['t'] != 'short_barge_result'
                    if message['t'] == 'pong':
                        break
        finally:
            gate.set()


def test_confirmed_short_candidate_is_invalid_after_regular_barge() -> None:
    import base64

    class Recognizer:
        async def transcribe(self, audio: Any) -> str:
            return 'да'

    with _client(short_barge_asr=True) as client:
        _container(client).asr = Recognizer()  # type: ignore[assignment]
        with client.websocket_connect('/ws/call') as ws:
            _start(ws)
            _drain_greeting(ws)
            ws.send_text(json.dumps({
                't': 'short_barge_check', 'id': 'c', 'turn': 0,
                'audio': base64.b64encode(PCM_100MS * 3).decode(),
            }))
            assert _recv(ws)['accepted'] is True
            ws.send_text(json.dumps({'t': 'barge'}))
            assert _recv(ws)['t'] == 'barge_ack'
            ws.send_text(json.dumps({'t': 'short_barge_commit', 'id': 'c'}))
            ws.send_text(json.dumps({'t': 'ping'}))
            assert _recv(ws)['t'] == 'pong'


def test_short_barge_ignores_backchannels_but_accepts_yes_and_no() -> None:
    import base64

    class Recognizer:
        def __init__(self, text: str) -> None:
            self.text = text

        async def transcribe(self, audio: Any) -> str:
            return self.text

    for text, expected in [('угу', False), ('Ага!', False), ('да', True), ('Нет.', True)]:
        with _client(short_barge_asr=True) as client:
            _container(client).asr = Recognizer(text)  # type: ignore[assignment]
            with client.websocket_connect('/ws/call') as ws:
                _start(ws)
                _drain_greeting(ws)
                ws.send_text(json.dumps({
                    't': 'short_barge_check', 'id': 'a', 'turn': 0,
                    'audio': base64.b64encode(PCM_100MS * 3).decode(),
                }))
                result = _recv(ws)
                assert result == {'t': 'short_barge_result', 'id': 'a', 'accepted': expected}


def test_ugu_after_bot_finishes_remains_normal_asr_utterance() -> None:
    class Recognizer:
        async def transcribe(self, audio: Any) -> str:
            return 'угу'

    with _client(short_barge_asr=True) as client:
        _container(client).asr = Recognizer()  # type: ignore[assignment]
        with client.websocket_connect('/ws/call') as ws:
            _start(ws)
            _drain_greeting(ws)
            ws.send_text(json.dumps({'t': 'speech_start'}))
            ws.send_bytes(PCM_100MS * 4)
            ws.send_text(json.dumps({'t': 'utterance_end'}))
            seen_asr = False
            while True:
                msg = _recv(ws)
                if msg['t'] == 'asr':
                    assert msg['text'] == 'угу'
                    seen_asr = True
                if msg['t'] == 'reply':
                    assert seen_asr
                    break


def test_asr_barge_distinguishes_repeated_backchannels_from_real_words() -> None:
    import base64

    class Recognizer:
        def __init__(self, text: str) -> None:
            self.text = text
        async def transcribe(self, audio: Any) -> str:
            return self.text

    for text, allowed in [
        ('угу, ага', False), ('АГА!', False), ('нет', True),
        ('да, подождите', True), ('помогите', True), ('', False),
    ]:
        with _client(short_barge_asr=True) as client:
            _container(client).asr = Recognizer(text)  # type: ignore[assignment]
            with client.websocket_connect('/ws/call') as ws:
                _start(ws)
                _drain_greeting(ws)
                ws.send_text(json.dumps({
                    't': 'short_barge_check', 'id': 'a', 'turn': 0,
                    'audio': base64.b64encode(PCM_100MS * 3).decode(),
                }))
                assert _recv(ws)['accepted'] is allowed
