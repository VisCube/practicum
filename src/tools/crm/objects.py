from dataclasses import dataclass

from src.tools.crm import raise_http_error, request_api


OBJECT_TYPES = {
    "1": "квартира",
    "6": "паркоместо",
    "12": "нежилое помещение",
    "UC_FKTL62": "кладовая",
    "11": "комната",
    "7": "МКД",
    "9": "МКД с паркингом",
    "8": "подземный паркинг",
    "10": "наземный паркинг",
    "31": "офисное здание",
}


@dataclass
class CRMObject:
    id: int
    title: str
    type_id: str
    type_name: str
    parent_id: int | None
    room: str | None
    kind: str | None = None


def get_object_by_address(
    street: str, house: str, object_type: str | int,
    *, number: str | None = None, city: str | None = None,
) -> CRMObject | None:
    payload = {"street": street, "house": house, "type": str(object_type)}
    if number is not None:
        payload["number"] = number
    if city is not None:
        payload["city"] = city

    response = request_api("POST", "/v1/objects/search", json=payload)
    match response.status_code:
        case 200:
            return CRMObject(**response.json()["object"])
        case 404:
            return None
        case 409:
            candidates = response.json().get("candidates")
            return CRMObject(**candidates[0]) if candidates else None
        case _:
            raise_http_error(response)
