from dataclasses import dataclass


@dataclass
class Resident:
    phone: str
    object_id: int


def get_resident(phone: str) -> Resident | None:
    return None
