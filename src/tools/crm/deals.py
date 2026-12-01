from dataclasses import dataclass
from threading import Lock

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


# TODO убрать после тестов
MOCK_DEALS = [
    dict(deal_id=1001, object_id=8796, description="Слабый напор горячей воды", status="В работе", deadline="2026-12-04"),
    dict(deal_id=1002, object_id=8800, description="Холодные радиаторы", status="В работе", deadline="2026-12-07"),
    dict(deal_id=1003, object_id=8800, description="Не работает домофон", status="Зарегистрирована", deadline=None),
    dict(deal_id=1004, object_id=8804, description="Перегорела лампа на этаже", status="Зарегистрирована", deadline=None),
    dict(deal_id=1005, object_id=8808, description="Протекает кран на кухне", status="Зарегистрирована", deadline=None),
]
mock_deals_lock = Lock()


def get_deal_by_id(deal_id: int):
    # TODO метод API
    # TODO проверять, имеет ли звонящий доступ к заявке по deal_id.
    return next(filter(lambda deal: deal["deal_id"] == deal_id, MOCK_DEALS), None)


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


def get_deals_by_object(object_id: int):
    # TODO метод API
    return [deal for deal in MOCK_DEALS if deal["object_id"] == object_id]


def update_deal(
    *,
    deal_id: int, lookup_token: str,
    description: str, classifier_id: int,
    object_id: int,
    last_name: str, first_name: str,
    middle_name: str | None = None,
) -> DealUpdateResult:
    # TODO метод API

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

    with mock_deals_lock:
        deal = get_deal_by_id(deal_id)
        fields = dict(object_id=object_id, classifier_id=classifier_id, description=description)
        if deal is None:
            MOCK_DEALS.append(dict(deal_id=deal_id, status="Зарегистрирована", deadline=None, **fields))
        else:
            deal.update(fields)

    return DealUpdateResult(status="updated", deal_id=deal_id)
