from dataclasses import dataclass

from src.tools.crm import raise_http_error, request_api


@dataclass
class DealLookupResult:
    deal_id: int
    lookup_token: str
    lookup_token_expires_at: str


@dataclass
class DealUpdateResult:
    status: str
    deal_id: int


def get_deal_by_number(number: str) -> DealLookupResult | None:
    return None


def get_deal_by_phone(
    phone: str, *,
    call_started_at: str | None = None,
    call_id: str | None = None,
) -> DealLookupResult:
    payload = {"phone": phone}
    if call_started_at is not None:
        payload["call_started_at"] = call_started_at
    if call_id is not None:
        payload["call_id"] = call_id

    response = request_api("POST", "/v1/deals/find", json=payload)
    if response.status_code != 200:
        raise_http_error(response)

    result = response.json()
    return DealLookupResult(
        deal_id=result["deal"]["id"],
        lookup_token=result["lookup_token"],
        lookup_token_expires_at=result["lookup_token_expires_at"]
    )


def get_deals_by_object(object_id: int) -> list[DealLookupResult]:
    return []


def update_deal(
    *,
    deal_id: int, lookup_token: str,
    description: str, classifier_id: int,
    object_id: int,
    last_name: str, first_name: str,
    middle_name: str | None = None,
) -> DealUpdateResult:
    # TODO

    # payload: dict[str, str | int] = {
    #     "deal_id": deal_id,
    #     "lookup_token": lookup_token,
    #     "description": description,
    #     "classifier_id": classifier_id,
    #     "object_id": object_id,
    #     "last_name": last_name,
    #     "first_name": first_name,
    # }
    # if middle_name is not None:
    #     payload["middle_name"] = middle_name
    #
    # response = request_api("POST", "/v1/deals/update", json=payload)
    # if response.status_code != 200:
    #     raise_http_error(response)
    #
    # result = response.json()
    # return DealUpdateResult(
    #     status=result["status"],
    #     deal_id=result["deal_id"],
    # )

    return DealUpdateResult(status="updated", deal_id=deal_id)
