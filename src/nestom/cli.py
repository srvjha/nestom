from typing import Any

from openai import OpenAIError
from openai.types import CompletionUsage

from nestom.agent import Agent
from nestom.llm import LLM, Messages, Tools
from nestom.tokens import TokenCounter


def show_tool_call(name: str, arguments: str) -> None:
    print(f"  [{name}] {arguments[:100]}")


def ask_approval(name: str, args: dict[str, Any]) -> bool:
    print(f"\n  Nestom wants to run {name}:")
    for key, value in args.items():
        print(f"  --- {key} ---\n{value}")
    return input("\n  allow? [y/N] ").strip().lower() == "y"


def show_session(session: TokenCounter) -> None:
    print(
        f"\n  [session] in {session.input_tokens:,} | out {session.output_tokens:,}"
        f" | ${session.cost:.6f}"
    )


def show_token_details(session: TokenCounter) -> None:
    if not session.calls:
        print("\n  No model calls yet.")
        return
    print("\n  Last call, input:")
    for label, count in session.last_input.items():
        print(f"    {label:<20} ~{count:,}")
    print("  Last call, output:")
    for label, count in session.last_output.items():
        print(f"    {label:<20} {count:,}")
    print(f"\n  Model calls this session: {session.calls}")
    show_session(session)


def main() -> None:
    session = TokenCounter()

    def show_usage(usage: CompletionUsage, messages: Messages, tools: Tools) -> None:
        session.add(usage, messages, tools)
        print(f"  [tokens] in {usage.prompt_tokens:,} | out {usage.completion_tokens:,}")

    llm = LLM(on_usage=show_usage)
    agent = Agent(llm, on_tool_call=show_tool_call, approve=ask_approval)
    print(f"Nestom ({llm.model}) - type '/tokens' for token details, 'exit' to quit")

    try:
        while True:
            user_input = input("\nyou > ").strip()
            if not user_input:
                continue
            if user_input == "exit":
                break
            if user_input == "/tokens":
                show_token_details(session)
                continue

            try:
                print(f"\nnestom > {agent.run(user_input)}")
            except OpenAIError as error:
                print(f"\nerror > {error}")
            show_session(session)
    except (EOFError, KeyboardInterrupt):
        print()
