from json import dumps, loads

from openai.types.chat import (
    ChatCompletionFunctionToolParam as FunctionTool,
    ChatCompletionMessageFunctionToolCall as FunctionToolCall
)
from openai.types.shared_params import FunctionDefinition

from src.tools.search import search_knowledge_base
from src.tools.telephony import transfer_to_operator
from src.tools.crm.classifier import get_category, get_category_names
from src.tools.crm.deals import get_deal_by_id, get_deal_by_phone, get_deals_by_object, update_deal
from src.tools.crm.objects import OBJECT_TYPES, get_object_by_address
from src.tools.crm.residents import get_resident


def get_tool_schemas() -> list[FunctionTool]:
    return [
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_category",
                description="Получить категорию и её JSON Schema",
                parameters={
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": get_category_names(),
                            "description": "Наиболее подходящая категория"
                        }
                    },
                    "required": ["category"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_resident",
                description="Найти жильца по номеру телефона",
                parameters={
                    "type": "object",
                    "properties": {
                        "phone": {
                            "type": "string",
                            "description": "Номер телефона, с которого поступил звонок"
                        }
                    },
                    "required": ["phone"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_object_by_address",
                description=(
                    "Найти объект по адресу и типу. При сообщении «Найдено несколько подходящих объектов» следуй правилу «Неоднозначный адрес». "
                    "Если объект не найден, перепроверь параметры и попробуй другой тип."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "street": {
                            "type": "string",
                            "description": "Название улицы без номера дома"
                        },
                        "house": {
                            "type": "string",
                            "description": "Номер дома с литерой или дробью, если есть"
                        },
                        "object_type": {
                            "type": "string",
                            "enum": list(OBJECT_TYPES),
                            "description": (
                                "Код типа объекта: "
                                f"{', '.join(f'{code} — {label}' for code, label in OBJECT_TYPES.items())}"
                            )
                        },
                        "classifier_id": {
                            "type": "integer",
                            "description": "ID категории из get_category"
                        },
                        "number": {
                            "type": "string",
                            "description": (
                                "Укажи номер квартиры, паркоместа, нежилого помещения, кладовой или комнаты. "
                                "Для здания или паркинга целиком пропусти это поле."
                            )
                        },
                        "city": {
                            "type": "string",
                            "description": "Город. Использовать только при необходимости"
                        }
                    },
                    "required": ["street", "house", "object_type"],
                    "additionalProperties": False
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_deal_by_id",
                description="Найти заявку по её номеру",
                parameters={
                    "type": "object",
                    "properties": {
                        "deal_id": {
                            "type": "integer",
                            "description": "ID заявки"
                        }
                    },
                    "required": ["deal_id"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_deal_by_phone",
                description="Найти сделку, связанную с текущим звонком",
                parameters={
                    "type": "object",
                    "properties": {
                        "phone": {
                            "type": "string",
                            "description": "Номер звонящего из контекста звонка"
                        },
                        "call_started_at": {
                            "type": "string",
                            "description": "Время начала звонка в формате ISO 8601 с часовым поясом, если известно"
                        },
                        "call_id": {
                            "type": "string",
                            "description": "Идентификатор звонка в Bitrix24, если известен"
                        }
                    },
                    "required": ["phone"],
                    "additionalProperties": False
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_deals_by_object",
                description="Найти актуальные заявки по ID объекта",
                parameters={
                    "type": "object",
                    "properties": {
                        "object_id": {
                            "type": "integer",
                            "description": "ID нужного объекта, найденного через get_object_by_address"
                        }
                    },
                    "required": ["object_id"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="update_deal",
                description="Заполнить поля существующей сделки текущего звонка",
                parameters={
                    "type": "object",
                    "properties": {
                        "deal_id": {
                            "type": "integer",
                            "description": "ID сделки из get_deal_by_phone"
                        },
                        "lookup_token": {
                            "type": "string",
                            "description": "Токен из get_deal_by_phone"
                        },
                        "description": {
                            "type": "string",
                            "description": "Описание обращения с уточняющими вопросами"
                        },
                        "classifier_id": {
                            "type": "integer",
                            "description": "ID категории из get_category"
                        },
                        "object_id": {
                            "type": "integer",
                            "description": "ID объекта проблемы из get_object_by_address"
                        },
                        "last_name": {
                            "type": "string",
                            "description": "Фамилия звонящего"
                        },
                        "first_name": {
                            "type": "string",
                            "description": "Имя звонящего"
                        },
                        "middle_name": {
                            "type": "string",
                            "description": "Отчество звонящего, если есть"
                        }
                    },
                    "required": [
                        "deal_id", "lookup_token", "description",
                        "classifier_id", "object_id", "last_name", "first_name"
                    ],
                    "additionalProperties": False
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="search_knowledge_base",
                description="Найти ответ на вопрос в базе знаний",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Вопрос звонящего"
                        }
                    },
                    "required": ["query"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="transfer_to_operator",
                description="Перевести диалог на живого оператора",
                parameters={
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Причина перевода на оператора"
                        },
                    },
                    "required": ["reason"]
                }
            )
        )
    ]


def handle_tool_call(tool_call: FunctionToolCall) -> str:
    name = tool_call.function.name
    function = TOOL_HANDLERS.get(name)

    if function is None:
        return dumps({"error": f"Неизвестный инструмент {name}"}, ensure_ascii=False)

    try:
        arguments = loads(tool_call.function.arguments)
    except (ValueError, RecursionError, TypeError):
        return dumps({"error": f"Некорректный JSON инструмента"}, ensure_ascii=False)

    try:
        result = function(**arguments)
    except Exception as error:
        result = {"error": str(error) or type(error).__name__}

    return dumps(result, ensure_ascii=False, default=vars)


TOOL_HANDLERS = {
    "get_category": get_category,
    "get_resident": get_resident,
    "get_object_by_address": get_object_by_address,

    "get_deal_by_id": get_deal_by_id,
    "get_deal_by_phone": get_deal_by_phone,
    "get_deals_by_object": get_deals_by_object,
    "update_deal": update_deal,

    "search_knowledge_base": search_knowledge_base,
    "transfer_to_operator": transfer_to_operator,
}
