from dataclasses import dataclass
from enum import Enum
from json import loads
from pathlib import Path
from threading import Lock
from time import monotonic
from unicodedata import normalize as normalize_unicode

from src.tools.crm import raise_http_error, request_api


class Action(str, Enum):
    TICKET = "ticket"
    CONSULT = "consult"
    TRANSFER = "transfer"
    RESTRICTED = "restricted"


@dataclass
class Category:
    id: int
    name: str
    action: Action = Action.TICKET
    parameters: dict | None = None


CATEGORIES_PATH = Path(__file__).parents[3] / "classifier" / "categories.json"
TTL_SECONDS = 60 * 60

categories: dict[str, Category] = {}
refresh_lock = Lock()
last_refresh: float | None = None


def get_category(category: str) -> Category | None:
    return refresh_categories().get(normalize(category))


def get_categories(action: Action | None = None) -> list[Category]:
    return [
        category for category in refresh_categories().values()
        if category.action != Action.RESTRICTED
        and (action is None or category.action == action)
    ]


def get_category_names(action: Action | None = None) -> list[str]:
    return [category.name for category in get_categories(action)]


def refresh_categories() -> dict[str, Category]:
    global categories, last_refresh

    with refresh_lock:
        if last_refresh is None or monotonic() - last_refresh >= TTL_SECONDS:
            categories = load_categories()
            last_refresh = monotonic()
        return categories


def load_categories() -> dict[str, Category]:
    response = request_api("GET", "/v1/classifiers")
    if response.status_code != 200:
        raise_http_error(response)

    local_categories = {
        normalize(name): settings for name, settings in
        loads(CATEGORIES_PATH.read_text(encoding="utf-8")).items()
    }

    remote_categories: dict[str, Category] = {}
    for item in response.json()["items"]:
        name = normalize(f"{item['path_text']} / {item['name']}")
        local = local_categories.get(name, {})

        remote_categories[name] = Category(
            id=item["id"],
            name=name,
            action=Action(local.get("action", Category.action)),
            parameters=local.get("parameters"),
        )

    return remote_categories


def normalize(name: str) -> str:
    return normalize_unicode("NFC", " ".join(name.split()))
