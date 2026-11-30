"""Контрактные тесты прототипа: без подключения к АТС."""

import json
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from assistant.api.app import create_app
from assistant.core.config import Settings

PATH = "/integrations/alltel24/events"
SECRET = "synthetic-test-secret"
AUTH = {"Authorization": "Bearer " + SECRET}


def client(**kwargs):
    return TestClient(create_app(Settings(_env_file=None, **kwargs)))


def enabled_client():
    return client(alltel_events_enabled=True, alltel_webhook_token=SECRET, debug_ui=False)


def test_disabled_by_default_and_empty_secret_fails_closed():
    with client() as c:
        assert c.post(PATH, json={}).status_code == 404
    with pytest.raises(ValidationError):
        Settings(_env_file=None, alltel_events_enabled=True, alltel_webhook_token=" ")


@pytest.mark.parametrize("kind", [
    "call_start", "call_answer", "call_end", "call_record", "show_card", "hide_card",
])
def test_documented_events_without_debug_ui(kind, caplog):
    body = {"event_type": kind, "call_id": "synthetic-id", "from_number": "70000000002",
            "record_uri": "https://example.invalid/private", "custom_fields": [{"x": "secret"}]}
    with caplog.at_level(logging.INFO), enabled_client() as c:
        response = c.post(PATH, json=body, headers=AUTH)
        assert response.status_code == 200
        assert response.json() == {"status": "received"}
    assert kind in caplog.text
    for private in ("synthetic-id", "70000000002", "example.invalid", SECRET, '"secret"'):
        assert private not in caplog.text


def test_authentication_before_reading_body():
    with enabled_client() as c:
        for header in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic abc"}):
            assert c.post(PATH, content=b"invalid", headers=header).status_code == 401
        assert c.post(PATH, json={"call_id": "x", "event_type": "call_start"},
                      headers={"Authorization": "bearer " + SECRET}).status_code == 200


def test_invalid_messages_and_size_limit():
    with enabled_client() as c:
        assert c.post(PATH, content=b"x", headers=AUTH).status_code == 415
        malformed = c.post(PATH, content=b"{", headers=AUTH | {"Content-Type": "application/json"})
        assert malformed.status_code == 400
        for data in ([], {}, {"call_id": "x", "event_type": "unknown"},
                     {"call_id": [], "event_type": "call_start"}):
            assert c.post(PATH, json=data, headers=AUTH).status_code == 400
        oversized = json.dumps({"call_id": "a", "event_type": "call_start", "x": "a" * 65536})
        assert c.post(PATH, content=oversized,
                      headers=AUTH | {"Content-Type": "application/json"}).status_code == 413


def test_repeated_and_out_of_order_events_are_acknowledged_not_deduplicated(caplog):
    with enabled_client() as c, caplog.at_level(logging.INFO):
        for kind in ("call_end", "call_start", "call_start"):
            response = c.post(PATH, headers=AUTH, json={"event_type": kind, "call_id": "id"})
            assert response.status_code == 200
    assert caplog.text.count("alltel24 event received:") == 3
