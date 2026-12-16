from json import dumps, loads

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageFunctionToolCall as FunctionToolCall,
    ChatCompletionMessageParam as Message,
    ChatCompletionSystemMessageParam as SystemMessage,
    ChatCompletionToolMessageParam as ToolMessage,
    ChatCompletionUserMessageParam as UserMessage
)

from src.config import FM_API_KEY, FM_BASE_URL, LLM_MODEL, SYSTEM_PROMPT
from src.response_filter import clean_response
from src.tools import get_tool_schemas, handle_tool_call
from src.tools.telephony import transfer_to_operator


class ToolCall:
    def __init__(self, name: str, arguments: dict, result: str):
        self.name = name
        self.arguments = arguments
        self.result = result


class Assistant:
    def __init__(self, phone: str):
        self.client = OpenAI(api_key=FM_API_KEY, base_url=FM_BASE_URL)
        self.messages: list[Message] = [
            SystemMessage(role="system", content=SYSTEM_PROMPT),
            SystemMessage(role="system", content=f"Звонок с номера {phone}")
        ]

    def handle_message(self, user_input: str) -> tuple[str, list[ToolCall]]:
        self.messages.append(UserMessage(role="user", content=user_input))
        tool_calls: list[ToolCall] = []

        try:
            tools = get_tool_schemas()
        except Exception:
            reason = "Классификатор обращений недоступен"
            result = transfer_to_operator(reason)
            tool_calls.append(ToolCall("transfer_to_operator", {"reason": reason}, dumps(result, ensure_ascii=False)))

            answer = "Произошла ошибка. Соединяю вас с оператором."
            self.messages.append({"role": "assistant", "content": answer})
            return answer, tool_calls

        for _ in range(5):
            round_start = len(tool_calls)
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=self.messages,
                tools=tools,
                temperature=0.2
            )
            message = response.choices[0].message
            self.messages.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                return clean_response(message.content), tool_calls

            for tool_call in message.tool_calls:
                if not isinstance(tool_call, FunctionToolCall):
                    continue

                result = handle_tool_call(tool_call)
                try:
                    arguments = loads(tool_call.function.arguments)
                except (ValueError, RecursionError, TypeError):
                    arguments = {}

                tool_calls.append(
                    ToolCall(
                        name=tool_call.function.name,
                        arguments=arguments if isinstance(arguments, dict) else {},
                        result=result,
                    )
                )

                self.messages.append(
                    ToolMessage(
                        role="tool",
                        tool_call_id=tool_call.id,
                        content=result,
                    )
                )

        answer = "Не удалось завершить запрос. Могу соединить вас с оператором?"
        for call in tool_calls[round_start:]:
            result = loads(call.result)
            if result is None or (isinstance(result, dict) and "error" in result):
                continue
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=self.messages,
                temperature=0.2,
            )
            answer = clean_response(response.choices[0].message.content) or answer
            break

        self.messages.append({"role": "assistant", "content": answer})
        return answer, tool_calls
