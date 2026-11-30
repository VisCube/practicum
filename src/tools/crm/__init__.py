from typing import NoReturn

import requests

from src.config import TERRITORY_API_KEY, TERRITORY_BASE_URL


HTTP_ERROR_DESCRIPTIONS = {
    400: "CRM отклонила запрос из-за некорректного формата данных.",
    401: "CRM не удалось авторизовать запрос.",
    403: "CRM отказала в доступе.",
    404: "В CRM не найдены запрошенные данные.",
    405: "CRM не поддерживает этот метод запроса.",
    409: "CRM обнаружила неоднозначность или конфликт данных.",
    413: "Запрос к CRM превышает допустимый размер.",
    422: "В запросе к CRM отсутствуют обязательные данные или указаны недопустимые значения.",
    429: "Превышен лимит запросов к CRM.",
    500: "В CRM произошла ошибка при обработке запроса.",
    502: "Сервис CRM временно недоступен.",
    503: "Сервис CRM временно недоступен.",
}


def raise_http_error(response: requests.Response) -> NoReturn:
    status = response.status_code
    raise requests.HTTPError(
        HTTP_ERROR_DESCRIPTIONS.get(status, f"HTTP {status}"),
        response=response,
    )


def request_api(
    method: str, route: str,
    *, json: dict | None = None
) -> requests.Response:
    return requests.request(
        method,
        TERRITORY_BASE_URL,
        params={"route": route},
        headers={"Authorization": f"Bearer {TERRITORY_API_KEY}"},
        json=json,
        timeout=10,
    )
