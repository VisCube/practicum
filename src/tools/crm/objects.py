from dataclasses import dataclass
from json import dumps

from src.tools.crm import raise_http_error, request_api
from src.tools.crm.classifier import get_category_by_id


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
    *, number: str | None = None, city: str | None = None, classifier_id: int | None = None,
) -> CRMObject:
    type_id = str(object_type)
    if classifier_id is not None:
        category = get_category_by_id(classifier_id)
        if category is None:
            raise ValueError(f"Категория с classifier_id={classifier_id} не найдена")

        allowed_types = [str(code) for code in (category.parameters or {}).get("object_types", [])]
        if allowed_types and type_id not in allowed_types:
            raise ValueError(
                f"Тип объекта {type_id} не подходит для категории «{category.name}». "
                f"Допустимые типы: {', '.join(allowed_types)}"
            )

    payload = {"street": street, "house": house, "type": type_id}
    if type_id in ("1", "6", "12", "UC_FKTL62", "11"):
        if not isinstance(number, str) or not number.strip():
            raise ValueError(f"Для поиска объекта типа «{OBJECT_TYPES[type_id]}» нужен его номер")
        payload["number"] = number
    if city is not None:
        payload["city"] = city

    response = request_api("POST", "/v1/objects/search", json=payload)
    match response.status_code:
        case 200:
            return CRMObject(**response.json()["object"])
        case 409:
            result = response.json()
            candidates = [
                {field: candidate.get(field) for field in ("title", "type_name", "room")}
                for candidate in (result.get("candidates") or [])
            ]
            raise_http_error(response, f"Найдено несколько подходящих объектов. {dumps(candidates, ensure_ascii=False)}")
        case _:
            raise_http_error(response)
