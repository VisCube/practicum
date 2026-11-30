from datetime import date
from random import randint

from tools.crm.classifier import get_category


ADDRESS_FIELDS = {"address", "street", "house", "apartment"}


class Ticket:
    def __init__(
        self,
        id: int,
        status: str,
        deadline: str,
        category: str,
        phone: str,
        description: str,
        object_id: int,
        **fields: str | int,
    ):
        self.id = id
        self.status = status
        self.deadline = deadline
        self.category = category
        self.phone = phone
        self.description = description
        self.object_id = object_id

        for name, value in fields.items():
            if name not in ADDRESS_FIELDS:
                setattr(self, name, value)


TICKETS: list[Ticket] = [
    Ticket(
        id=1234,
        phone="+79990000001",
        category="Освещение, электричество / Неисправность освещения в подъезде / во дворе",
        object_id=56372,
        resident="Иванов Иван Иванович", entry=1,
        description="Не работает освещение в подъезде",
        status="В работе",
        deadline="10.11.2026",
    ),
    Ticket(
        id=5678,
        phone="+79990000004",
        category="Водоснабжение / Нарушение качества услуги холодного, горячего водоснабжения",
        object_id=8796,
        description="Слабый напор горячей воды",
        status="Зарегистрирована",
        deadline="12.11.2026",
    ),
    Ticket(
        id=3456,
        phone="+79990000002",
        category="Домофоны, шлагбаумы, ворота, видеонаблюдение / Неисправность домофона, переговорного устройства, считывателя, кнопки открывания",
        object_id=56372,
        resident="Васильева Василиса Васильевна", entry=2,
        description="Не работает домофон",
        status="В работе",
        deadline="11.11.2026",
    ),
    Ticket(
        id=7890,
        phone="+79990000003",
        category="Отопление / Протечка отопления",
        object_id=8802,
        resident="Петров Пётр Петрович",
        description="Протекает труба отопления",
        status="Выполнена",
        deadline="05.11.2026",
    ),
]


def create_ticket(
    category: str,
    phone: str,
    description: str,
    object_id: int,
    resident: str,
    **fields: str | int,
) -> Ticket | dict:
    if not (category_info := get_category(category)):
        return {"error": "category not found"}
    if category_info.action != "ticket":
        return {"error": "category is not ticketable"}

    fields = {"resident": resident, **fields}
    required = (category_info.parameters or {}).get("required", [])
    if missing := [field for field in required if field not in ADDRESS_FIELDS and field not in fields]:
        return {"missing_fields": missing}

    data = Ticket(
        id=randint(1234, 7890),
        phone=phone,
        description=description,
        object_id=object_id,
        category=category_info.name,
        status="Зарегистрирована",
        deadline=date.today().strftime("%d.%m.%Y"),
        **fields
    )

    TICKETS.append(data)
    return data


def get_ticket(number: str) -> Ticket | None:
    return next(
        (ticket for ticket in TICKETS if str(ticket.id) == number.strip()),
        None,
    )


def get_tickets_by_object(object_id: int) -> list[Ticket]:
    return [ticket for ticket in TICKETS if ticket.object_id == object_id]
