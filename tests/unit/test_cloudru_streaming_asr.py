from __future__ import annotations

import asyncio
import base64
import json
import struct
from unittest.mock import AsyncMock

import pytest

from assistant.api.routes.voice_ws import VoiceConnection
from assistant.services.asr.base import AsrError
from assistant.services.asr.cloudru_streaming import (
    CloudRuStreamSession,
    Resample16To24,
    realtime_url,
)


def test_resampling_independent_of_packet_boundaries():
    pcm = b"".join(struct.pack("<h", i * 123 - 3000) for i in range(40))
    expected = Resample16To24().convert(pcm)
    converter = Resample16To24()
    actual = b"".join(converter.convert(pcm[i : i + 7]) for i in range(0, len(pcm), 7))
    assert actual == expected
    assert len(actual) // 2 == 59
    assert struct.unpack_from("<h", actual)[0] == -3000


def test_url_for_realtime():
    assert realtime_url("https://foundation-models.api.cloud.ru/v1", "GigaChat/GigaASR") == (
        "wss://foundation-models.api.cloud.ru/v1/realtime?model=GigaChat/GigaASR"
    )
    with pytest.raises(AsrError):
        realtime_url("http://example.com/v1", "x")


class FakeSocket:
    def __init__(self):
        self.events = asyncio.Queue()
        self.events.put_nowait(json.dumps({"type": "session.created"}))
        self.sent = []

    async def send(self, raw):
        item = json.loads(raw)
        self.sent.append(item)
        if item["type"] == "session.update":
            await self.events.put(json.dumps({"type": "session.updated"}))
        elif item["type"] == "input_audio_buffer.commit":
            await self.events.put(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "transcript": "тестовая фраза",
                    }
                )
            )

    async def recv(self):
        return await self.events.get()


class Connection:
    def __init__(self, socket):
        self.socket = socket

    async def __aenter__(self):
        return self.socket

    async def __aexit__(self, *args):
        pass


@pytest.mark.asyncio
async def test_real_time_protocol_sends_before_commit(monkeypatch):
    socket = FakeSocket()
    args = {}

    def connect(url, **kwargs):
        args.update(url=url, **kwargs)
        return Connection(socket)

    monkeypatch.setattr("websockets.asyncio.client.connect", connect)
    session = CloudRuStreamSession(
        base="https://example.com/v1", key="secret", model="GigaChat/GigaASR", timeout=2
    )
    session.feed(b"\x10\x00" * 1600)
    for _ in range(50):
        if any(event["type"] == "input_audio_buffer.append" for event in socket.sent):
            break
        await asyncio.sleep(0.001)
    assert any(event["type"] == "input_audio_buffer.append" for event in socket.sent)
    assert not any(event["type"] == "input_audio_buffer.commit" for event in socket.sent)
    assert await session.finish() == "тестовая фраза"
    assert socket.sent[-1]["type"] == "input_audio_buffer.commit"
    assert args["subprotocols"] == ["realtime"]
    frames = [base64.b64decode(x["audio"]) for x in socket.sent if "audio" in x]
    assert len(frames) == 2
    assert sum(map(len, frames)) in (23998, 24000)


@pytest.mark.asyncio
async def test_stream_failure_does_not_switch_to_another_recognizer():
    from types import SimpleNamespace

    stream = SimpleNamespace(finish=AsyncMock(side_effect=AsrError("error")))
    asr = SimpleNamespace(transcribe=AsyncMock(return_value="резерв"))
    c = object.__new__(VoiceConnection)
    c.container = SimpleNamespace(asr=asr, settings=SimpleNamespace(asr_itn=True))
    with pytest.raises(AsrError):
        await c._recognize(b"\x00\x00", stream)
    assert asr.transcribe.await_count == 0


@pytest.mark.asyncio
async def test_empty_stream_does_not_send_audio_to_fallback():
    from types import SimpleNamespace

    stream = SimpleNamespace(finish=AsyncMock(return_value=""))
    asr = SimpleNamespace(transcribe=AsyncMock(return_value="wrong"))
    c = object.__new__(VoiceConnection)
    c.container = SimpleNamespace(asr=asr, settings=SimpleNamespace(asr_itn=True))
    assert await c._recognize(b"\x00\x00", stream) == ""
    assert asr.transcribe.await_count == 0


@pytest.mark.asyncio
async def test_result_does_not_wait_for_slow_socket_close(monkeypatch):
    socket = FakeSocket()
    close_started = asyncio.Event()
    close_allowed = asyncio.Event()

    class SlowClose(Connection):
        async def __aexit__(self, *args):
            close_started.set()
            await close_allowed.wait()

    monkeypatch.setattr(
        "websockets.asyncio.client.connect", lambda *args, **kwargs: SlowClose(socket)
    )
    session = CloudRuStreamSession(
        base="https://example.com/v1", key="secret", model="GigaChat/GigaASR", timeout=1
    )
    session.feed(b"\x10\x00" * 1600)
    try:
        assert await asyncio.wait_for(session.finish(), timeout=0.2) == "тестовая фраза"
        await asyncio.wait_for(close_started.wait(), 0.2)
        assert not session.task.done()
        session.cancel()
        assert not session.task.cancelled()
    finally:
        close_allowed.set()
        await asyncio.wait_for(session.task, 0.5)


@pytest.mark.asyncio
async def test_provider_failure_is_not_treated_as_empty_transcript(monkeypatch):
    socket = FakeSocket()
    socket.events = asyncio.Queue()
    socket.events.put_nowait(json.dumps({"type": "error"}))
    monkeypatch.setattr(
        "websockets.asyncio.client.connect", lambda *args, **kwargs: Connection(socket)
    )
    session = CloudRuStreamSession(
        base="https://example.com/v1", key="secret", model="GigaChat/GigaASR", timeout=1
    )
    with pytest.raises(AsrError):
        await session.finish()


def test_streaming_settings_read_environment(monkeypatch):
    from assistant.core.config import Settings

    monkeypatch.setenv("CLOUDRU_STREAMING_ASR", "true")
    monkeypatch.setenv("CLOUDRU_STREAMING_ASR_MODEL", "custom/stream-model")
    monkeypatch.setenv("STT_MODEL", "custom/fallback-model")
    settings = Settings(_env_file=None)
    assert settings.cloudru_streaming_asr is True
    assert settings.cloudru_streaming_asr_model == "custom/stream-model"
    assert settings.stt_model == "custom/fallback-model"


@pytest.mark.asyncio
async def test_configured_model_is_sent_in_url_and_session(monkeypatch):
    socket = FakeSocket()
    args = {}

    def connect(url, **kwargs):
        args["url"] = url
        return Connection(socket)

    monkeypatch.setattr("websockets.asyncio.client.connect", connect)
    session = CloudRuStreamSession(
        base="https://example.com/v1", key="secret", model="custom/model", timeout=1
    )
    session.feed(b"\x00\x00" * 1600)
    assert await session.finish() == "тестовая фраза"
    await session.task
    assert args["url"].endswith("model=custom/model")
    assert socket.sent[0]["session"]["input_audio_transcription"]["model"] == "custom/model"


@pytest.mark.asyncio
async def test_socket_close_failure_does_not_discard_final_text(monkeypatch):
    socket = FakeSocket()

    class FailedClose(Connection):
        async def __aexit__(self, *args):
            raise OSError("close failed")

    monkeypatch.setattr(
        "websockets.asyncio.client.connect", lambda *args, **kwargs: FailedClose(socket)
    )
    session = CloudRuStreamSession(
        base="https://example.com/v1", key="secret", model="custom/model", timeout=1
    )
    session.feed(b"\x00\x00" * 1600)
    assert await session.finish() == "тестовая фраза"
    await asyncio.gather(session.task, return_exceptions=True)
    assert not session.error


@pytest.mark.asyncio
async def test_missing_stream_is_error_when_streaming_selected():
    from types import SimpleNamespace

    asr = SimpleNamespace(transcribe=AsyncMock(return_value="must not be used"))
    connection = object.__new__(VoiceConnection)
    connection.container = SimpleNamespace(
        asr=asr, settings=SimpleNamespace(cloudru_streaming_asr=True)
    )
    with pytest.raises(AsrError):
        await connection._recognize(b"\x00\x00" * 800, None)
    asr.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_streaming_http_adapter_uses_giga_and_not_whisper(monkeypatch):
    from assistant.core.models import Audio
    from assistant.services.asr.cloudru_streaming import CloudRuStreamingAsr

    instances = []

    class Stream:
        def __init__(self, **kwargs):
            self.params = kwargs
            self.frames = []
            instances.append(self)

        def feed(self, frame):
            self.frames.append(frame)

        async def finish(self):
            return "тест"

        def cancel(self):
            pass

    monkeypatch.setattr("assistant.services.asr.cloudru_streaming.CloudRuStreamSession", Stream)
    adapter = CloudRuStreamingAsr(
        base="https://example.com/v1",
        key="secret",
        model="custom/model",
        timeout=2,
        use_itn=False,
    )
    pcm = b"\x00\x01" * 20000
    assert await adapter.transcribe(Audio(data=pcm, mime="audio/pcm")) == "тест"
    assert b"".join(instances[0].frames) == pcm
    assert instances[0].params["model"] == "custom/model"
    with pytest.raises(AsrError):
        await adapter.transcribe(Audio(data=b"x", mime="audio/webm"))


def test_selected_asr_adapter_and_invalid_settings():
    from assistant.api.dependencies import _build_asr
    from assistant.core.config import Settings
    from assistant.services.asr.cloudru import CloudRuAsr
    from assistant.services.asr.cloudru_streaming import CloudRuStreamingAsr

    normal = Settings(asr_adapter="cloudru", cloudru_streaming_asr=False, _env_file=None)
    stream = Settings(asr_adapter="cloudru", cloudru_streaming_asr=True, _env_file=None)
    assert isinstance(_build_asr(normal), CloudRuAsr)
    assert isinstance(_build_asr(stream), CloudRuStreamingAsr)
    with pytest.raises(ValueError, match="ASR_ADAPTER"):
        _build_asr(Settings(asr_adapter="fake", cloudru_streaming_asr=True, _env_file=None))
    with pytest.raises(ValueError, match="ASR_SAMPLE_RATE"):
        _build_asr(
            Settings(
                asr_adapter="cloudru",
                cloudru_streaming_asr=True,
                asr_sample_rate=8000,
                _env_file=None,
            )
        )
