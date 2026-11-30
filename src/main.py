from src.assistant import Assistant


def main() -> None:
    assistant = Assistant(phone="+70000000002")

    do_loop(assistant, "")
    while True:
        do_loop(assistant, input("> ").strip())


def do_loop(assistant: Assistant, user_input: str) -> None:
    response, tool_calls = assistant.handle_message(user_input)

    for call in tool_calls:
        print(f"[{call.name}] {call.arguments} -> {call.result}")

    print(response)


if __name__ == "__main__":
    main()
