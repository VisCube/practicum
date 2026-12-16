from typing import NoReturn

import requests

from src.config import TERRITORY_API_KEY, TERRITORY_BASE_URL


HTTP_CODES = {
    200: "Запрос выполнен",
    202: "Повторить запрос позже",
    400: "Некорректное тело запроса",
    401: "Ошибка авторизации",
    403: "Отказано в доступе",
    404: "Данные не найдены",
    405: "Неверный HTTP-метод",
    409: "Неоднозначность или конфликт данных",
    413: "Тело запроса слишком велико",
    422: "Недопустимые данные запроса",
    429: "Превышен лимит запросов",
    500: "Ошибка обработки или временная недоступность",
    502: "Ошибка обработки или временная недоступность",
    503: "Ошибка обработки или временная недоступность",
}


def raise_http_error(response: requests.Response, message: str | None = None) -> NoReturn:
    status = response.status_code
    raise requests.HTTPError(message or HTTP_CODES.get(status, f"HTTP {status}"), response=response)


def request_api(method: str, route: str,*, json: dict | None = None) -> requests.Response:
    return requests.request(
        method,
        TERRITORY_BASE_URL,
        params={"route": route},
        headers={"Authorization": f"Bearer {TERRITORY_API_KEY}"},
        json=json,
        timeout=10,
    )
