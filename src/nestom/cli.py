from openai import OpenAIError

from nestom.agent import Agent
from nestom.llm import LLM


def show_tool_call(name: str, arguments: str) -> None:
    print(f"  [{name}] {arguments}")


def main() -> None:
    llm = LLM()
    agent = Agent(llm, on_tool_call=show_tool_call)
    print(f"Nestom ({llm.model}) - type 'exit' to quit")

    try:
        while True:
            user_input = input("\nyou > ").strip()
            if not user_input:
                continue
            if user_input == "exit":
                break

            try:
                print(f"\nnestom > {agent.run(user_input)}")
            except OpenAIError as error:
                print(f"\nerror > {error}")
    except (EOFError, KeyboardInterrupt):
        print()
