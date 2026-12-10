from typing import Any

from openai import OpenAIError
from openai.types import CompletionUsage

from nestom.agent import Agent
from nestom.llm import LLM, Messages, Tools
from nestom.tokens import TokenCounter, input_breakdown, output_breakdown


def show_tool_call(name: str, arguments: str) -> None:
    print(f"  [{name}] {arguments[:100]}")


def ask_approval(name: str, args: dict[str, Any]) -> bool:
    print(f"\n  Nestom wants to run {name}:")
    for key, value in args.items():
        print(f"  --- {key} ---\n{value}")
    return input("\n  allow? [y/N] ").strip().lower() == "y"


def main() -> None:
    session = TokenCounter()

    def show_usage(usage: CompletionUsage, messages: Messages, tools: Tools) -> None:
        session.add(usage)
        print(f"\n  [input] {usage.prompt_tokens:,} tokens")
        for label, count in input_breakdown(usage, messages, tools).items():
            print(f"    {label:<20} ~{count:,}")
        print(f"  [output] {usage.completion_tokens:,} tokens")
        for label, count in output_breakdown(usage).items():
            print(f"    {label:<20} {count:,}")

    llm = LLM(on_usage=show_usage)
    agent = Agent(llm, on_tool_call=show_tool_call, approve=ask_approval)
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
            print(
                f"\n  [session] in {session.input_tokens:,} | out {session.output_tokens:,}"
                f" | ${session.cost:.6f}"
            )
    except (EOFError, KeyboardInterrupt):
        print()
