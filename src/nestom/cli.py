import argparse
import time
from dataclasses import replace

import questionary
from openai import OpenAIError
from openai.types import CompletionUsage

from nestom import views
from nestom.agent import Agent
from nestom.llm import LLM, Messages, Tools
from nestom.memory import load_memories
from nestom.prompt import Prompt, toolbar_text
from nestom.session import Session
from nestom.tokens import TokenCounter
from nestom.tools import WORKSPACE
from nestom.ui import UI, keys_hidden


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


def save_memory(agent: Agent, ui: UI) -> None:
    """Ask the model what to remember from this chat. Ctrl+C skips it."""
    ui.wait("choosing what to remember", hint="Ctrl+C skips")
    try:
        with keys_hidden():
            ui.notice(f"Memory: {agent.remember()}")
    except KeyboardInterrupt:
        ui.notice("Memory: skipped")


def main() -> None:
    session = open_session()
    tokens = TokenCounter()
    ui = UI()

    def count_usage(usage: CompletionUsage, messages: Messages, tools: Tools) -> None:
        tokens.add(usage, messages, tools)

    llm = LLM(on_usage=count_usage)
    agent = Agent(
        llm,
        session,
        on_tool_call=ui.tool_call,
        approve=ui.approve,
        on_notice=ui.notice,
        on_text=ui.text,
        on_helper_tool_call=ui.helper_tool_call,
        on_tool_result=ui.tool_result,
        on_helper_tool_result=ui.helper_tool_result,
    )
    resuming = f"{session.title} ({len(agent.messages) - 1} messages)" if len(agent.messages) > 1 else None
    ui.show(views.welcome(llm.model, WORKSPACE.name, resuming))
    prompt = Prompt(toolbar=lambda: toolbar_text(llm.model, WORKSPACE.name, agent.context_tokens(), tokens))

    try:
        while True:
            ui.show("")
            user_input = prompt.read().strip()
            if not user_input:
                continue
            if user_input in ("exit", "/exit"):
                break
            if user_input == "/tokens":
                ui.block(views.token_details(tokens, llm.last_provider))
                continue
            if user_input == "/facts":
                ui.block(views.facts_view(agent.facts))
                continue
            if user_input == "/compact":
                ui.wait("compacting")
                ui.notice(agent.compact())
                continue
            if user_input == "/memory":
                ui.block(views.memories_view(load_memories(agent.memory_path)))
                continue
            if user_input == "/remember":
                save_memory(agent, ui)
                continue

            before, started = replace(tokens), time.monotonic()
            ui.start_turn()
            try:
                with keys_hidden():
                    agent.run(user_input)
            except OpenAIError as error:
                ui.error(str(error))
            except KeyboardInterrupt:
                ui.stopped()
            ui.end_turn(views.turn_summary(before, tokens, time.monotonic() - started))
    except (EOFError, KeyboardInterrupt):
        ui.show("")
    if agent.needs_remembering:
        save_memory(agent, ui)
