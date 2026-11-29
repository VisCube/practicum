"""Интеграционные тесты API через TestClient"""

from pathlib import Path

from fastapi.testclient import TestClient

from assistant.api.app import create_app
from assistant.core.config import Settings

DATA = Path(__file__).resolve().parents[2] / "data"
KNOWN = "+79990000001"


def _client(**kwargs) -> TestClient:
    """Собирает тестовый клиент с реальными данными из /data и заданными настройками"""
    settings = Settings(data_dir=DATA, debug_ui=True, _env_file=None, **kwargs)
    return TestClient(create_app(settings))


def _turn(client: TestClient, call_id: str, text: str, phone: str = KNOWN) -> dict:
    """Отправляет реплику через /call/turn и возвращает распакованный JSON-ответ"""
    return client.post("/call/turn", json={"call_id": call_id, "phone": phone, "text": text}).json()


def test_health_and_debug_config():
    with _client() as client:
        assert client.get("/health").json()["status"] == "ok"
        cfg = client.get("/debug/config").json()
        assert cfg["asr"] == "fake" and cfg["tts"] == "fake" and len(cfg["demo_phones"]) == 3
        assert "html" in client.get("/debug/").text.lower()


def test_debug_ui_not_cached_and_versioned():
    """Статика стенда не кешируется, а в /debug/config есть отпечаток сборки.

    Иначе после деплоя браузер показывает вчерашний HTML и «фиксы не работают».
    """
    with _client() as client:
        page = client.get("/debug/")
        assert "no-store" in page.headers["cache-control"]
        build = client.get("/debug/config").json()["ui_build"]
        assert len(build) == 8


def test_comparison_pages_are_removed():
    with _client() as client:
        for path in ("/debug/baseline", "/debug/pre-ws", "/debug/ws-audio-trial"):
            assert client.get(path).status_code == 404


def test_telephony_contract_full_call():
    with _client() as client:
        response = client.post("/call/start", json={"phone": KNOWN}).json()
        call_id = response["call_id"]
        assert response["text"].startswith("Здравствуйте, Иван Иванович")
        assert response["events"][0]["type"] == "outage_notice"
        assert response["audio_b64"] is None  # FakeTts → браузер озвучит сам
        assert response["init"]["identified"] is True
        assert response["init"]["caller"]["full_name"] == "Иванов Иван Иванович"
        assert response["init"]["context"]["outages_found"] == 1

        response = _turn(client, call_id, "течёт из батареи")
        assert response["state"] == "confirm"
        response = _turn(client, call_id, "да")
        assert response["state"] == "done" and response["events"][0]["type"] == "appeal_created"
        assert response["events"][0]["payload"]["escalated"] is False

        view = client.get(f"/debug/call/{call_id}").json()
        assert view["owner"] == "Иванов Иван Иванович" and len(view["appeals"]) == 1
        outbox = client.get("/debug/outbox").json()
        assert outbox[0]["appeal"]["slots"]["leak_source"] == "из батареи"


def test_complaint_flags_and_operator_request_transfers():
    with _client() as client:
        call_id = client.post("/call/start", json={"phone": KNOWN}).json()["call_id"]

        response = _turn(client, call_id, "напишу в прокуратуру, течёт из батареи")
        assert response["transfer"] is False and response["state"] == "confirm"
        assert [e["type"] for e in response["events"]] == ["escalated"]
        assert response["events"][0]["payload"]["markers"] == ["прокуратура"]
        assert response["text"].startswith("Понимаю вас.")

        response = _turn(client, call_id, "дайте оператора")
        assert response["transfer"] is True and response["state"] == "transferred"
        transfer_event = response["events"][0]
        assert transfer_event["type"] == "transfer"
        assert transfer_event["payload"]["reason"] == "клиент просит оператора"
        assert transfer_event["payload"]["topic"].startswith("Протечка")
        assert transfer_event["payload"]["escalated"] is True


def test_debug_say_audio_with_fake_asr_returns_silence():
    with _client() as client:
        call_id = client.post("/call/start", json={"phone": "+70000000000"}).json()["call_id"]
        response = client.post(
            f"/debug/call/{call_id}/say-audio", content=b"\x00" * 3200,
            headers={"Content-Type": "audio/pcm", "X-Phone": "+70000000000"},
        ).json()
        assert response["heard"] == "" and response["text"] == ""


def test_turn_reports_stage_timings():
    """Ответ бота приносит тайминги этапов: по ним видно, что тормозит — asr, диалог или tts."""
    with _client() as client:
        response = client.post("/call/start", json={"phone": KNOWN}).json()
        assert set(response["timings"]) == {"dialog", "tts"}
        assert all(isinstance(value, int) and value >= 0 for value in response["timings"].values())
        call_id = response["call_id"]

        # тишина в записи: ASR отработал, дальше хода нет — этап asr всё равно измерен
        silent = client.post(
            f"/debug/call/{call_id}/say-audio", content=b"\x00" * 3200,
            headers={"Content-Type": "audio/pcm", "X-Phone": KNOWN},
        ).json()
        assert silent["heard"] == "" and set(silent["timings"]) == {"asr"}

        probe = client.post("/debug/asr", content=b"\x00" * 3200,
                            headers={"Content-Type": "audio/pcm"}).json()
        assert isinstance(probe["ms"], int)


def test_debug_warmup_returns_stage_times():
    """Прогрев адаптеров на старте звонка — чтобы первый ход не платил за холодный старт."""
    with _client() as client:
        response = client.post("/debug/warmup")
        assert response.status_code == 200
        assert "tts" in response.json()


def test_debug_disabled_in_prod():
    settings = Settings(data_dir=DATA, debug_ui=False, _env_file=None)
    with TestClient(create_app(settings)) as client:
        assert client.get("/debug/config").status_code == 404
        assert client.get("/health").status_code == 200


def test_end_call_drops_session():
    with _client() as client:
        call_id = client.post("/call/start", json={"phone": KNOWN}).json()["call_id"]
        _turn(client, call_id, "как проходит поверка счётчика")
        response = _turn(client, call_id, "спасибо, всё")
        assert response["end_call"] is True
        assert client.get(f"/debug/call/{call_id}").status_code == 404


def test_debug_say_returns_heard():
    with _client() as client:
        call_id = client.post("/call/start", json={"phone": KNOWN}).json()["call_id"]
        response = client.post(
            f"/debug/call/{call_id}/say",
            json={"call_id": call_id, "phone": KNOWN, "text": "нет воды"},
        ).json()
        assert response["heard"] == "нет воды" and response["state"] == "confirm"

def test_asr_probe_uses_streaming_model_when_selected(monkeypatch):
    from assistant.services.asr.base import AsrError
    from assistant.services.asr.cloudru import CloudRuAsr
    from assistant.services.asr.cloudru_streaming import CloudRuStreamSession

    calls = []

    def feed(self, pcm):
        calls.append((self.model, pcm))

    async def finish(self):
        raise AsrError("поток недоступен")

    async def whisper(self, audio):
        raise AssertionError("Не должен вызываться Whisper")

    monkeypatch.setattr(CloudRuStreamSession, "feed", feed)
    monkeypatch.setattr(CloudRuStreamSession, "finish", finish)
    monkeypatch.setattr(CloudRuAsr, "transcribe", whisper)
    with _client(asr_adapter="cloudru", fm_api_key="test", cloudru_streaming_asr=True,
                 cloudru_streaming_asr_model="test/stream") as client:
        response = client.post("/debug/asr", content=b"\x00" * 3200,
                               headers={"Content-Type": "audio/pcm"})
        assert response.status_code == 502
        assert ("test/stream", b"\x00" * 3200) in calls
        assert all(model == "test/stream" for model, _ in calls)


def test_debug_config_displays_selected_models_without_fallback():
    base = dict(asr_adapter="cloudru", tts_adapter="cloudru", fm_api_key="test",
                cloudru_streaming_asr_model="example/stream", stt_model="example/whisper",
                cloudru_tts_model="example/tts")
    for streaming, expected in ((True, "example/stream"), (False, "example/whisper")):
        with _client(**base, cloudru_streaming_asr=streaming) as client:
            cfg = client.get("/debug/config").json()
            assert cfg["asr_model"] == expected
            assert cfg["tts_model"] == "example/tts"
            assert cfg["llm_model"] is None
            assert "asr_fallback_model" not in cfg


def test_debug_stand_assets_are_served_without_cache_and_only_from_allowlist():
    import re

    from assistant.api.routes.debug import _ASSET_FILES

    with _client() as client:
        page = client.get("/debug/")
        urls = re.findall(r'(?:src|href)="(/debug/assets/[^"]+)"', page.text)
        assert len(urls) == len(_ASSET_FILES)
        assert {url.removeprefix("/debug/assets/") for url in urls} == set(_ASSET_FILES)
        for url in urls:
            response = client.get(url)
            assert response.status_code == 200
            assert "no-store" in response.headers["cache-control"]
            expected = "text/css" if url.endswith(".css") else "application/javascript"
            assert expected in response.headers["content-type"]
            assert response.headers["x-content-type-options"] == "nosniff"
        assert client.get("/debug/assets/unknown.js").status_code == 404
        assert client.get("/debug/assets/%2e%2e/index.html").status_code == 404


def test_ui_build_changes_when_js_or_css_changes(tmp_path, monkeypatch):
    import shutil

    from assistant.api.routes import debug

    static = tmp_path / "static"
    shutil.copytree(debug._HTML.parent, static)
    monkeypatch.setattr(debug, "_HTML", static / "index.html")
    monkeypatch.setattr(debug, "_HTML_CACHE", None)
    _, first, mark = debug._load_static_bundle()
    assert mark == "barge-50-reply-llm"
    js = static / "assets/js/dom-state.js"
    js.write_text(js.read_text() + "\n// change\n")
    _, second, _ = debug._load_static_bundle()
    assert second != first
    css = static / "assets/css/stand.css"
    css.write_text(css.read_text() + "\n/* change */\n")
    _, third, _ = debug._load_static_bundle()
    assert third != second


def test_static_assets_absent_when_debug_ui_disabled():
    settings = Settings(data_dir=DATA, debug_ui=False, _env_file=None)
    with TestClient(create_app(settings)) as client:
        assert client.get("/debug/assets/css/stand.css").status_code == 404


def test_debug_config_advertises_cloudru_voice_selection():
    from assistant.services.tts.cloudru import CLOUDRU_VOICES

    with _client(tts_adapter="cloudru", fm_api_key="test") as client:
        cfg = client.get("/debug/config").json()
        assert set(cfg["tts_speakers"]) == set(CLOUDRU_VOICES)
        assert cfg["tts_speaker"] == "Bab-Freespeech"


def test_deployed_revisions_are_from_build_metadata(tmp_path, monkeypatch):
    import json

    from assistant.api.routes import debug

    metadata = tmp_path / 'build-info.json'
    monkeypatch.setattr(debug, '_BUILD_INFO', metadata)
    with _client() as client:
        def revisions():
            return client.get('/debug/config').json()['deployed_revisions']

        assert revisions() == {'stand': None, 'author': None, 'source_clean': None}
        metadata.write_text(json.dumps({'stand': 'a' * 40, 'author': 'b' * 40,
                                        'source_clean': True}))
        assert revisions() == {'stand': 'a' * 40, 'author': 'b' * 40, 'source_clean': True}
        metadata.write_text(json.dumps({'stand': '<bad>', 'author': 'b' * 40,
                                        'source_clean': False}))
        assert revisions() == {'stand': None, 'author': 'b' * 40, 'source_clean': False}
        metadata.write_text('{broken')
        assert revisions() == {'stand': None, 'author': None, 'source_clean': None}
