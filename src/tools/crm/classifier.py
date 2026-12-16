from collections.abc import Collection
from dataclasses import dataclass
from difflib import get_close_matches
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
    query = normalize(category)
    if not query:
        return None

    candidates = get_categories()
    match = find_category_name(query, candidates, cutoff=0.83)
    return candidates[match] if match is not None else None


def get_category_by_id(classifier_id: int) -> Category | None:
    return next(
        (category for category in get_categories().values() if category.id == classifier_id),
        None,
    )


def get_categories(action: Action | None = None) -> dict[str, Category]:
    return {
        name: category for name, category in refresh_categories().items()
        if category.action != Action.RESTRICTED
        and (action is None or category.action == action)
    }


def get_category_names(action: Action | None = None) -> list[str]:
    return list(get_categories(action))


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
        match = find_category_name(name, local_categories)
        local = local_categories[match] if match is not None else {}

        remote_categories[name] = Category(
            id=item["id"],
            name=name,
            action=Action(local.get("action", Category.action)),
            parameters=local.get("parameters"),
        )

    return remote_categories


def find_category_name(query: str, candidates: Collection[str], *, cutoff: float | None = None) -> str | None:
    if cutoff is None:
        cutoff = max(0.8, (len(query) - 2) / len(query))
    matches = get_close_matches(query, candidates, n=1, cutoff=cutoff)
    return matches[0] if matches else None


def normalize(name: str) -> str:
    return normalize_unicode("NFC", " ".join(name.casefold().split()))
