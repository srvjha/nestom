from openai import OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from nestom.llm import LLM

SYSTEM_PROMPT = "You are Nestom, a coding assistant running in the user's terminal. Be concise."


def main() -> None:
    llm = LLM()
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    print(f"Nestom ({llm.model}) - type 'exit' to quit")

    try:
        while True:
            user_input = input("\nyou > ").strip()
            if not user_input:
                continue
            if user_input == "exit":
                break

            messages.append({"role": "user", "content": user_input})
            try:
                reply = llm.chat(messages)
            except OpenAIError as error:
                messages.pop()
                print(f"\nerror > {error}")
                continue

            messages.append({"role": "assistant", "content": reply.content})
            print(f"\nnestom > {reply.content}")
    except (EOFError, KeyboardInterrupt):
        print()
