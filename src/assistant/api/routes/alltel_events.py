"""Отключённый по умолчанию прототип приёма событий Alltel24.

Ответ подтверждает только разбор запроса: данные не хранятся и не обрабатываются.
"""

from __future__ import annotations

import hmac
import json
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

log = logging.getLogger(__name__)
MAX_BODY_BYTES = 64 * 1024
EVENT_TYPES = frozenset({
    "call_start", "call_answer", "call_end", "call_record", "show_card", "hide_card",
})


def create_router(token: str) -> APIRouter:
    router = APIRouter(prefix="/integrations/alltel24", tags=["alltel24"])
    expected = token.encode("utf-8")

    def error(status: int, code: str) -> JSONResponse:
        return JSONResponse({"status": "error", "error": code}, status_code=status)

    @router.post("/events")
    async def receive_event(request: Request) -> JSONResponse:
        # Ошибочные секреты и содержимое запроса никогда не записываем в журнал.
        authorization = request.headers.get("authorization", "")
        scheme, sep, credentials = authorization.partition(" ")
        if (not sep or scheme.lower() != "bearer" or not credentials
                or not hmac.compare_digest(credentials.encode("utf-8"), expected)):
            return error(401, "unauthorized")
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return error(415, "json_required")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BODY_BYTES:
                return error(413, "body_too_large")
            data.extend(chunk)
        try:
            payload: Any = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return error(400, "invalid_json")
        if not isinstance(payload, dict):
            return error(400, "invalid_event")
        event = payload.get("event_type")
        call_id = payload.get("call_id")
        if (not isinstance(event, str) or event not in EVENT_TYPES
                or not isinstance(call_id, str) or not call_id.strip() or len(call_id) > 256):
            return error(400, "invalid_event")
        log.info("alltel24 event received: %s (content not retained)", event)
        return JSONResponse({"status": "received"})

    return router
