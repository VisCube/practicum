from dataclasses import asdict
from json import dumps, loads

from openai.types.chat import (
    ChatCompletionFunctionToolParam as FunctionTool,
    ChatCompletionMessageFunctionToolCall as FunctionToolCall
)
from openai.types.shared_params import FunctionDefinition

from src.tools.search import search_knowledge_base
from src.tools.telephony import transfer_to_operator
from tools.crm.classifier import Action, get_category, get_category_names
from tools.crm.deals import find_deal
from tools.crm.objects import OBJECT_TYPES, search_object
from tools.crm_mock.residents import Resident, get_resident_by_phone
from tools.crm_mock.tickets import (
    create_ticket,
    get_ticket,
    get_tickets_by_object,
)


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
                            "enum": get_category_names()
                        }
                    },
                    "required": ["category"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_resident_by_phone",
                description="Получить жильца по номеру телефона",
                parameters={
                    "type": "object",
                    "properties": {
                        "phone": {
                            "type": "string",
                            "description": "Номер телефона жильца"
                        }
                    },
                    "required": ["phone"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="find_deal",
                description="Найти сделку в CRM, связанную с текущим звонком",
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
                name="search_object",
                description="Найти карточку объекта в CRM. При неудаче перепроверить параметры и повторить.",
                parameters={
                    "type": "object",
                    "properties": {
                        "street": {
                            "type": "string",
                            "description": "Название улицы без номера дома"
                        },
                        "house": {
                            "type": "string",
                            "description": "Номер дома с литерой или дробью, если они есть"
                        },
                        "object_type": {
                            "type": "string",
                            "enum": list(OBJECT_TYPES),
                            "description": (
                                "Код типа объекта: "
                                f"{', '.join(f'{code} — {label}' for code, label in OBJECT_TYPES.items())}"
                            )
                        },
                        "number": {
                            "type": "string",
                            "description": "Номер объекта. Передавать для всех типов, кроме здания"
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
                name="get_ticket",
                description="Получить заявку по её номеру",
                parameters={
                    "type": "object",
                    "properties": {
                        "number": {
                            "type": "string",
                            "description": "Номер заявки"
                        }
                    },
                    "required": ["number"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="get_tickets_by_object",
                description="Получить заявки по ID объекта в CRM.",
                parameters={
                    "type": "object",
                    "properties": {
                        "object_id": {
                            "type": "integer",
                            "description": "ID из search_object или object_id из get_resident_by_phone"
                        }
                    },
                    "required": ["object_id"]
                }
            )
        ),
        FunctionTool(
            type="function",
            function=FunctionDefinition(
                name="create_ticket",
                description="Создать заявку в CRM",
                parameters={
                    "type": "object",
                    "properties": {
                        "phone": {
                            "type": "string",
                            "description": "Номер телефона звонящего"
                        },
                        "category": {
                            "type": "string",
                            "enum": get_category_names(Action.TICKET),
                            "description": "Наиболее подходящая категория обращения из классификатора"
                        },
                        "object_id": {
                            "type": "integer",
                            "description": "ID объекта по адресу проблемы"
                        },
                        "resident": {
                            "type": "string",
                            "description": "ФИО звонящего"
                        },
                        "description": {
                            "type": "string",
                            "description": "Краткая суммаризация обращения"
                        }
                    },
                    "required": ["category", "phone", "description", "object_id", "resident"],
                    "additionalProperties": {"type": ["string", "integer"]}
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
    function = TOOL_HANDLERS[tool_call.function.name]
    arguments = loads(tool_call.function.arguments)

    try:
        result = function(**arguments)
    except Exception as error:
        result = {"error": str(error) or type(error).__name__}

    return dumps(result, ensure_ascii=False, default=vars)


TOOL_HANDLERS = {
    "get_resident_by_phone": get_resident_by_phone,
    "find_deal": find_deal,
    "search_object": search_object,
    "get_ticket": get_ticket,
    "get_tickets_by_object": get_tickets_by_object,
    "get_category": get_category,
    "create_ticket": create_ticket,
    "transfer_to_operator": transfer_to_operator,
    "search_knowledge_base": search_knowledge_base
}
