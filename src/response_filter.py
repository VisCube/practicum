import re


STATUS_RE = re.compile(
    r"^\s*(?:"
    r"(?:we\s+)?(?:are\s+)?"
    r"(?:wait(?:ing)?\s+for|await(?:ing)?)"
    r"\s+(?:the\s+)?user(?:'s)?"
    r"(?:\s+(?:input|response))?"
    r"|"
    r"(?:ожидаю|ожидаем|ожидание|жду|ждём|ждем)"
    r"\s+(?:ответ(?:а)?|ввод(?:а)?)\s+пользователя"
    r"|ожидается\s+ответ\s+пользователя"
    r")\s*[.!?…]*\s*$",
    re.IGNORECASE,
)


def clean_response(content: str | None) -> str:
    if not content:
        return ""

    # Разбиваем ответ на непустые строки.
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ]

    if not lines:
        return ""

    # Одна строка - всегда возвращаем без проверок
    if len(lines) == 1:
        return lines[0]

    # Отбрасываем с конца все служебные строки
    while len(lines) > 1 and (
        lines[-1].startswith(("(", "[", ".", "-"))  # строка в скобках
        or STATUS_RE.fullmatch(lines[-1])  # служебная строка
        or re.search(r"[a-zA-Z]", lines[-1])  # строка на английском
    ):
        lines.pop()

    return lines[-1]