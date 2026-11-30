from dataclasses import dataclass

from src.tools.crm import raise_http_error, request_api


@dataclass
class TicketLookup:
    deal_id: int
    lookup_token: str


def find_deal(
    phone: str, *,
    call_started_at: str | None = None, call_id: str | None = None,
) -> TicketLookup:
    payload = {"phone": phone}
    if call_started_at is not None:
        payload["call_started_at"] = call_started_at
    if call_id is not None:
        payload["call_id"] = call_id

    response = request_api("POST", "/v1/deals/find", json=payload)
    if response.status_code != 200:
        raise_http_error(response)

    result = response.json()
    return TicketLookup(
        deal_id=result["deal"]["id"],
        lookup_token=result["lookup_token"]
    )
