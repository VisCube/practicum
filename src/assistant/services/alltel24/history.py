"""Чтение истории по коллекции Alltel24 API (release). Без автоматических повторов."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit

import httpx

MAX_BYTES = 1024 * 1024
MAX_PAGE_SIZE = 20


def valid_api_base(base: str) -> bool:
    try:
        url = urlsplit(base)
        return (url.scheme == "https" and url.hostname == "lk.alltel24.ru"
                and url.port in (None, 443) and not url.username and not url.password
                and not url.query and not url.fragment and url.path in ("", "/"))
    except ValueError:
        return False


async def list_calls(base: str, token: str, phone: str, page: int) -> tuple[int, dict[str, Any]]:
    """Получить страницу; секрет никогда не возвращается клиенту или не логируется тут."""
    if not valid_api_base(base) or not token:
        raise ValueError("history configuration invalid")
    if type(page) is not int or not 1 <= page <= 1000:
        raise ValueError("invalid page")
    async with (
        httpx.AsyncClient(timeout=6.0, follow_redirects=False, trust_env=False) as client,
        client.stream(
            "GET", base.rstrip("/") + "/api/company/v1/statistics/list",
            params={"page": page, "limit": MAX_PAGE_SIZE, "filters[client_number]": phone},
            headers={"Authorization": "Bearer " + token, "Accept": "application/json"},
        ) as response,
    ):
        if response.status_code != 200:
            return response.status_code, {}
        buf = bytearray()
        async for chunk in response.aiter_bytes():
            if len(buf) + len(chunk) > MAX_BYTES:
                raise ValueError("history response too large")
            buf.extend(chunk)
        result = json.loads(buf)
        if not isinstance(result, dict):
            raise ValueError("invalid history response")
        return response.status_code, result
