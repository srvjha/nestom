import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import pytest
from openai import OpenAIError

from nestom import cli, memory
from nestom.agent import HELPER_PROMPT, SYSTEM_PROMPT, Helper
from nestom.facts import Fact
from nestom.memory import EXPIRE_AFTER_DAYS, Memory, apply_memory_changes, load_memories, save_memories
from fakes import FakeLLM, reply
from test_agent import make_agent

START = date(2026, 12, 1)


class TypedLines:
    """Stands in for the prompt: returns the given lines in order, then acts like Ctrl+D."""

    def __init__(self, lines: tuple[str, ...], toolbar: Callable[[], str]) -> None:
        self.lines = iter(lines)
        self.toolbar = toolbar

    def read(self) -> str:
        self.toolbar()
        try:
            return next(self.lines)
        except StopIteration:
            raise EOFError from None


def run_chat(monkeypatch: pytest.MonkeyPatch, llm: FakeLLM, *lines: str) -> None:
    """Run the real terminal chat with the fake model, typing the given lines, then Ctrl+D."""
    monkeypatch.setattr(sys, "argv", ["nestom"])
    monkeypatch.setattr(cli, "LLM", lambda on_usage: llm)
    monkeypatch.setattr(cli, "Prompt", lambda toolbar: TypedLines(lines, toolbar))
    cli.main()


def set_today(monkeypatch: pytest.MonkeyPatch, day: date) -> None:
    monkeypatch.setattr(memory, "today", lambda: day)


def new_chat_system_prompt(workspace: Path) -> str:
    return str(make_agent(workspace, FakeLLM()).messages[0].get("content"))


def active(memories: list[Memory]) -> list[str]:
    return [m.fact.text for m in memories if m.fact.removed is None]


def test_saving_at_exit_is_in_the_next_chats_system_prompt(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(reply("Hi Sam"), summary="ADD: The user's name is Sam\nADD TEMPORARY: Fixing auth.py")
    run_chat(monkeypatch, llm, "I'm Sam, I'm fixing auth.py", "exit")
    assert "Choose what to remember" in llm.requests[-1][-1]["content"]

    system = new_chat_system_prompt(isolated)
    assert system.startswith(SYSTEM_PROMPT)
    assert "# Memory from earlier chats in this folder\n1. The user's name is Sam\n2. [temporary] Fixing auth.py\n" in system


def test_ctrl_d_also_saves(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_chat(monkeypatch, FakeLLM(reply("Hi"), summary="ADD: Uses tabs"), "hi")
    assert active(load_memories(make_agent(isolated, FakeLLM()).memory_path)) == ["Uses tabs"]


def test_no_message_means_no_save_call(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(summary="ADD: Should not be saved")
    run_chat(monkeypatch, llm, "/memory", "exit")
    assert llm.requests == []


def test_ctrl_c_during_the_save_skips_it(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class StoppedLLM(FakeLLM):
        def chat(self, messages, tools, tool_choice="auto", on_text=None):
            if tool_choice == "none":
                raise KeyboardInterrupt
            return super().chat(messages, tools, tool_choice, on_text)

    run_chat(monkeypatch, StoppedLLM(reply("Hi")), "hi")
    assert not make_agent(isolated, FakeLLM()).memory_path.exists()


def test_remember_reports_what_changed(isolated: Path) -> None:
    agent = make_agent(isolated, FakeLLM(reply("ok"), summary="- ADD: Name is Sam\nADD: Uses tabs"))
    assert agent.remember() == "Nothing to remember yet."
    agent.run("hi")
    assert agent.remember().startswith("added 2\n")
    assert agent.remember() == "nothing new"
    assert not agent.needs_remembering


@pytest.mark.parametrize("summary", ["Sure! I'll remember that you like tabs.", "", "ADD: Fine\nand this isn't"])
def test_a_garbled_save_changes_nothing(isolated: Path, summary: str) -> None:
    agent = make_agent(isolated, FakeLLM(reply("ok"), summary=summary))
    agent.run("hi")
    assert agent.remember().startswith("Saving failed")
    assert not agent.memory_path.exists()
    assert agent.needs_remembering


def test_a_failed_save_changes_nothing(isolated: Path) -> None:
    class DownLLM(FakeLLM):
        def chat(self, messages, tools, tool_choice="auto", on_text=None):
            if tool_choice == "none":
                raise OpenAIError("API is down")
            return super().chat(messages, tools, tool_choice, on_text)

    agent = make_agent(isolated, DownLLM(reply("ok")))
    saved = [Memory(Fact("Name is Sam"), "2026-12-01", "2026-12-01")]
    save_memories(agent.memory_path, saved)
    agent.run("hi")
    assert agent.remember() == "Saving failed, so nothing was changed: API is down"
    assert load_memories(agent.memory_path) == saved


def test_system_prompt_is_unchanged_without_memories(isolated: Path) -> None:
    agent = make_agent(isolated, FakeLLM())
    save_memories(agent.memory_path, [Memory(Fact("Old", removed="wrong"), "2026-12-01", "2026-12-01")])
    assert new_chat_system_prompt(isolated) == SYSTEM_PROMPT


def test_unused_temporary_memories_expire_after_14_days(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "memory.json"
    set_today(monkeypatch, START)
    memories, _ = apply_memory_changes([], "ADD: Name is Sam\nADD TEMPORARY: Fixing auth.py")
    save_memories(path, memories)

    set_today(monkeypatch, START + timedelta(days=EXPIRE_AFTER_DAYS - 1))
    assert active(load_memories(path)) == ["Name is Sam", "Fixing auth.py"]
    set_today(monkeypatch, START + timedelta(days=EXPIRE_AFTER_DAYS))
    memories = load_memories(path)
    assert active(memories) == ["Name is Sam"]
    assert memories[1].fact.removed == "not used in 14 days"

    set_today(monkeypatch, START + timedelta(days=1000))
    assert active(load_memories(path)) == ["Name is Sam"]


def test_used_refreshes_the_date(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "memory.json"
    memories = [Memory(Fact("Fixing auth.py", temporary=True), "2026-12-01", "2026-12-01")]
    set_today(monkeypatch, START + timedelta(days=10))
    memories, _ = apply_memory_changes(memories, "USED: 1")
    assert memories[0].used == "2026-12-11"
    save_memories(path, memories)

    set_today(monkeypatch, START + timedelta(days=20))
    assert active(load_memories(path)) == ["Fixing auth.py"]


def test_memories_are_never_expired_by_compactions() -> None:
    memories = [Memory(Fact("Fixing auth.py", temporary=True), "2026-12-01", "2026-12-01")]
    for _ in range(10):
        memories, _ = apply_memory_changes(memories, "NONE")
    assert memories[0].fact.removed is None and memories[0].fact.unused == 0


def test_updates_and_removals_keep_numbers_and_reasons(monkeypatch: pytest.MonkeyPatch) -> None:
    set_today(monkeypatch, START)
    memories = [Memory(Fact("Prefers TypeScript"), "2026-11-01", "2026-11-01"), Memory(Fact("Port 80"), "2026-11-01", "2026-11-01")]
    memories, log = apply_memory_changes(memories, "UPDATE 1: Prefers Python\nREMOVE 2: the user changed it")
    assert str(memories[0].fact) == "Prefers Python (before: Prefers TypeScript)"
    assert memories[0].used == "2026-12-01" and memories[0].added == "2026-11-01"
    assert memories[1].fact.removed == "the user changed it" and memories[1].used == "2026-11-01"
    assert len(log) == 2


def test_helpers_dont_get_the_memories(isolated: Path) -> None:
    agent = make_agent(isolated, FakeLLM())
    save_memories(agent.memory_path, [Memory(Fact("The user's name is Sam"), "2026-12-01", "2026-12-01")])
    assert "Sam" in new_chat_system_prompt(isolated)
    assert Helper(FakeLLM(), lambda name, args: None, lambda name, args: True).messages[0].get("content") == HELPER_PROMPT  # type: ignore[arg-type]
