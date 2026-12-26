import argparse
from typing import Any

import questionary
from openai import OpenAIError
from openai.types import CompletionUsage

from nestom.agent import Agent
from nestom.facts import Fact
from nestom.llm import LLM, Messages, Tools
from nestom.memory import Memory, load_memories
from nestom.prompt import Prompt, toolbar_text
from nestom.session import Session
from nestom.tokens import TokenCounter, cached_tokens
from nestom.tools import WORKSPACE
from nestom.ui import console, welcome


def show_tool_call(name: str, arguments: str) -> None:
    print(f"  [{name}] {arguments[:100]}")


def show_helper_tool_call(name: str, arguments: str) -> None:
    print(f"    [sub-agent] [{name}] {arguments[:100]}")


class ReplyPrinter:
    """Prints a reply as it streams in, starting with 'nestom >' and ending with a new line."""

    def __init__(self) -> None:
        self.started = False

    def write(self, text: str) -> None:
        if not self.started:
            text = text.lstrip()
            if not text:
                return
            print("\nnestom > ", end="")
            self.started = True
        print(text, end="", flush=True)

    def end(self) -> None:
        if self.started:
            print()
            self.started = False


def show_notice(text: str) -> None:
    print(f"\n  [context] {text}")


def ask_approval(name: str, args: dict[str, Any]) -> bool:
    print(f"\n  Nestom wants to run {name}:")
    for key, value in args.items():
        print(f"  --- {key} ---\n{value}")
    return input("\n  allow? [y/N] ").strip().lower() == "y"


def pick_session(sessions: list[Session]) -> Session:
    choices = [
        questionary.Choice(f"{session.last_used:%d %b %H:%M}  {session.title}", value=session)
        for session in sessions
    ]
    chosen = questionary.select("Resume a session", choices=choices).ask()
    if chosen is None:
        raise SystemExit
    return chosen


def open_session() -> Session:
    parser = argparse.ArgumentParser(prog="nestom", description="A coding agent for your terminal.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--continue",
        dest="continue_last",
        action="store_true",
        help="continue the last session from this folder",
    )
    group.add_argument(
        "--resume", action="store_true", help="pick a session from this folder to resume"
    )
    args = parser.parse_args()

    if args.continue_last or args.resume:
        sessions = Session.all(WORKSPACE)
        if sessions:
            return pick_session(sessions) if args.resume else sessions[0]
        print("No saved sessions for this folder, starting a new one.")
    return Session.new(WORKSPACE)


def input_text(total: int, cached: int) -> str:
    return f"in {total:,} ({cached:,} cached)" if cached else f"in {total:,}"


def show_totals(tokens: TokenCounter) -> None:
    print(
        f"\n  [session] {input_text(tokens.input_tokens, tokens.cached_tokens)}"
        f" | out {tokens.output_tokens:,} | ${tokens.cost:.6f}"
    )


def show_token_details(tokens: TokenCounter, provider: str) -> None:
    if not tokens.calls:
        print("\n  No model calls yet.")
        return
    print("\n  Last call, input:")
    for label, count in tokens.last_input.items():
        print(f"    {label:<20} ~{count:,}")
    print("  Last call, output:")
    for label, count in tokens.last_output.items():
        print(f"    {label:<20} {count:,}")
    print(f"\n  Model calls this session: {tokens.calls}, last one served by {provider or 'unknown'}")
    show_totals(tokens)


def show_facts(facts: list[Fact]) -> None:
    if not facts:
        print("\n  No pinned facts yet. They are created when the chat is compacted.")
        return
    numbered = list(enumerate(facts, start=1))
    print("\n  Pinned facts:")
    for number, fact in numbered:
        if fact.removed is None:
            print(f"    {number}. {fact}")
    if any(fact.removed for fact in facts):
        print("  Removed, no longer sent to the model:")
    for number, fact in numbered:
        if fact.removed:
            print(f"    {number}. {fact.text} ({fact.removed})")


def show_memories(memories: list[Memory]) -> None:
    if not memories:
        print("\n  No memories yet. They are saved when a chat ends, or with /remember.")
        return
    numbered = list(enumerate(memories, start=1))
    print("\n  Memories from earlier chats in this folder:")
    for number, memory in numbered:
        if memory.fact.removed is None:
            last_used = f" (last used {memory.used})" if memory.fact.temporary else ""
            print(f"    {number}. {memory.fact}{last_used}")
    if any(memory.fact.removed for memory in memories):
        print("  Removed, no longer sent to the model:")
    for number, memory in numbered:
        if memory.fact.removed:
            print(f"    {number}. {memory.fact.text} ({memory.fact.removed})")


def save_memory(agent: Agent) -> None:
    """Ask the model what to remember from this chat. Ctrl+C skips it."""
    print("\n  [memory] Choosing what to remember (Ctrl+C skips)...")
    try:
        print(f"  [memory] {agent.remember()}")
    except KeyboardInterrupt:
        print()


def main() -> None:
    session = open_session()
    tokens = TokenCounter()
    printer = ReplyPrinter()

    def on_tool_call(name: str, arguments: str) -> None:
        printer.end()
        show_tool_call(name, arguments)

    def show_usage(usage: CompletionUsage, messages: Messages, tools: Tools) -> None:
        printer.end()
        tokens.add(usage, messages, tools)
        print(f"  [tokens] {input_text(usage.prompt_tokens, cached_tokens(usage))} | out {usage.completion_tokens:,}")

    llm = LLM(on_usage=show_usage)
    agent = Agent(
        llm,
        session,
        on_tool_call=on_tool_call,
        approve=ask_approval,
        on_notice=show_notice,
        on_text=printer.write,
        on_helper_tool_call=show_helper_tool_call,
    )
    resuming = f"{session.title} ({len(agent.messages) - 1} messages)" if len(agent.messages) > 1 else None
    console.print(welcome(llm.model, WORKSPACE.name, resuming))
    prompt = Prompt(toolbar=lambda: toolbar_text(llm.model, WORKSPACE.name, agent.context_tokens(), tokens))

    try:
        while True:
            console.print()
            user_input = prompt.read().strip()
            if not user_input:
                continue
            if user_input in ("exit", "/exit"):
                break
            if user_input == "/tokens":
                show_token_details(tokens, llm.last_provider)
                continue
            if user_input == "/facts":
                show_facts(agent.facts)
                continue
            if user_input == "/compact":
                show_notice(agent.compact())
                continue
            if user_input == "/memory":
                show_memories(load_memories(agent.memory_path))
                continue
            if user_input == "/remember":
                save_memory(agent)
                continue

            try:
                agent.run(user_input)
                printer.end()
            except OpenAIError as error:
                printer.end()
                print(f"\nerror > {error}")
            except KeyboardInterrupt:
                printer.end()
                print("\n  [stopped] Ctrl+C again at the prompt quits.")
            show_totals(tokens)
    except (EOFError, KeyboardInterrupt):
        print()
    if agent.needs_remembering:
        save_memory(agent)
