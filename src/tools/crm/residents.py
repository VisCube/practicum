from dataclasses import dataclass
from re import sub


@dataclass
class Resident:
    phone: str
    object_id: int | None = None
    last_name: str | None = None
    first_name: str | None = None
    middle_name: str | None = None


# TODO убрать после тестов
MOCK_RESIDENTS: list[Resident] = [
    Resident(phone="+70000000002", object_id=8796, last_name="Тестов", first_name="Иван", middle_name="Петрович"),
    Resident(phone="+70000000003", last_name="Орлова", first_name="Анна", middle_name="Сергеевна"),
    Resident(phone="+70000000004", object_id=8800, last_name="Волкова", first_name="Елена", middle_name="Михайловна"),
    Resident(phone="+70000000005", last_name="Соколов", first_name="Дмитрий", middle_name="Андреевич"),
    Resident(phone="+70000000006", object_id=8804, last_name="Крылов", first_name="Максим", middle_name="Олегович"),
    Resident(phone="+70000000007"),
    Resident(phone="+70000000008", object_id=8808),
    Resident(phone="+70000000009"),
    Resident(phone="+70000000010", object_id=8812),
    Resident(phone="+70000000011"),
]


def normalize_phone(phone: str) -> str:
    phone = sub(r"[\s()+-]", "", phone)
    if len(phone) == 11 and phone.startswith(("7", "8")):
        phone = phone[1:]
    return f"+7{phone}"


def get_resident(phone: str) -> Resident | None:
    # TODO метод API
    normalized_phone = normalize_phone(phone)
    return next(filter(lambda resident: resident.phone == normalized_phone, MOCK_RESIDENTS), None)
