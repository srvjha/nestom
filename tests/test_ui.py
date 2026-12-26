import json
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from openai.types import CompletionUsage
from openai.types.completion_usage import PromptTokensDetails
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console, RenderableType

from nestom.facts import Fact
from nestom.memory import Memory
from nestom.prompt import CommandCompleter, short, suggestions, toolbar_text
from nestom.tokens import TokenCounter
from nestom.views import (
    facts_view,
    key_argument,
    memories_view,
    one_line,
    result_summary,
    split_finished,
    token_details,
    tool_call_line,
    tool_result_line,
    turn_summary,
)


def test_slash_shows_every_command() -> None:
    commands = [command for command, _ in suggestions("/")]
    assert commands == ["/help", "/tokens", "/facts", "/compact", "/memory", "/remember", "/exit"]


def test_suggestions_narrow_as_you_type() -> None:
    assert suggestions("/me") == [("/memory", "what it remembers from earlier chats")]
    assert [command for command, _ in suggestions("/re")] == ["/remember"]
    assert suggestions("/nope") == []


def test_normal_messages_get_no_suggestions() -> None:
    assert suggestions("") == []
    assert suggestions("explain this") == []
    assert suggestions("/tokens please") == []


def test_completer_replaces_what_was_typed() -> None:
    completions = list(CommandCompleter().get_completions(Document("/to"), CompleteEvent()))
    assert [(c.text, c.start_position, c.display_meta_text) for c in completions] == [
        ("/tokens", -3, "where the tokens went")
    ]


def test_short_token_counts() -> None:
    assert [short(n) for n in (850, 1500, 12_345, 250_000)] == ["850", "1.5K", "12K", "250K"]


def test_toolbar_before_any_call() -> None:
    assert toolbar_text("qwen", "app", 900, TokenCounter()) == "qwen · app · context ~900/250K (0%) · $0.000000"


def test_toolbar_after_calls() -> None:
    tokens = TokenCounter()
    for _ in range(2):
        tokens.add(usage(10_000, 7_500, 0.01), [], [])
    assert toolbar_text("qwen", "app", 50_000, tokens) == "qwen · app · context ~50K/250K (20%) · 75% cached · $0.0200"


def render(renderable: RenderableType, width: int = 80) -> str:
    """The renderable as plain text, without the spaces at the end of each line."""
    console = Console(file=StringIO(), width=width, color_system=None)
    console.print(renderable)
    output: str = console.file.getvalue()  # type: ignore[attr-defined]
    return "".join(line.rstrip() + "\n" for line in output.splitlines())


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("read_file", '{"path": "src/app.py"}', "src/app.py"),
        ("list_files", "{}", "."),
        ("run_command", '{"command": "uv run pytest -q"}', "uv run pytest -q"),
        ("run_command", '{"command": "echo a\\necho b"}', "echo a…"),
        ("delegate_task", '{"task": "Find the bug"}', "Find the bug"),
        ("read_file", "not json", "not json"),
        ("read_file", '{"wrong": 1}', '{"wrong": 1}'),
    ],
)
def test_key_argument(name: str, arguments: str, expected: str) -> None:
    assert key_argument(name, arguments) == expected


def test_long_arguments_are_cut() -> None:
    assert one_line("x" * 300) == "x" * 199 + "…"


def test_tool_call_line() -> None:
    assert render(tool_call_line("read_file", '{"path": "a.py"}')) == "▸ read_file  a.py\n"
    assert render(tool_call_line("read_file", '{"path": "a.py"}', helper=True)) == "  ↳ read_file  a.py\n"
    assert render(tool_call_line("run_command", json.dumps({"command": "x" * 100})), width=40).endswith("x…\n")


@pytest.mark.parametrize(
    ("name", "result", "expected"),
    [
        ("read_file", "a\nb\nc", ("read 3 lines", False)),
        ("read_file", "a\n[truncated: showing 1 of 9 characters]", ("read 2 lines (cut short)", False)),
        ("list_files", "a.py\nsrc/", ("2 entries", False)),
        ("list_files", "(empty)", ("empty folder", False)),
        ("create_file", "Created a.py", ("created", False)),
        ("write_file", "Wrote a.py", ("wrote", False)),
        ("edit_file", "Edited a.py", ("edited", False)),
        ("delete_file", "Deleted a.py", ("deleted", False)),
        ("run_command", "[exit code 0]\nok\nok", ("exit 0 · 2 lines", False)),
        ("run_command", "[exit code 1]\n(no output)", ("exit 1 · no output", True)),
        ("run_command", "[stopped after 120 seconds]\nhang", ("stopped after 120 seconds · 1 line", True)),
        ("delegate_task", "It is in a.py\nline 3", ("sub-agent finished · 2 lines", False)),
        ("edit_file", "Error: old_text must match exactly once", ("old_text must match exactly once", True)),
        ("edit_file", "The user declined this action. Nothing was changed.", ("declined, nothing changed", False)),
    ],
)
def test_result_summary(name: str, result: str, expected: tuple[str, bool]) -> None:
    assert result_summary(name, result) == expected


def test_errors_show_paths_inside_the_workspace(isolated: Path) -> None:
    error = f"Error: [Errno 2] No such file or directory: '{isolated}/a.py'"
    assert result_summary("read_file", error) == ("[Errno 2] No such file or directory: 'a.py'", True)


def test_result_lines_are_indented_under_their_call() -> None:
    assert render(tool_result_line("read_file", "a")) == "  └ read 1 line\n"
    assert render(tool_result_line("read_file", "a", helper=True)) == "    └ read 1 line\n"


def test_finished_paragraphs_are_split_off() -> None:
    assert split_finished("One.\n\nTwo.\n\nThr") == ("One.", "Two.\n\nThr")
    assert split_finished("One.\n\nTw") == ("", "One.\n\nTw")  # the next line may still become a list


def test_lists_and_code_blocks_are_never_split() -> None:
    assert split_finished("1. a\n\n2. b\n\nmore")[0] == ""
    assert split_finished("```\ncode\n\nmore code\n```\n\nAfter\n")[0] == "```\ncode\n\nmore code\n```"


def usage(prompt: int, cached: int, cost: float) -> CompletionUsage:
    result = CompletionUsage(
        prompt_tokens=prompt,
        completion_tokens=100,
        total_tokens=prompt + 100,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached),
    )
    result.cost = cost  # type: ignore[attr-defined]
    return result


def test_turn_summary_counts_only_this_turn() -> None:
    tokens = TokenCounter()
    tokens.add(usage(1000, 0, 0.001), [], [])
    before = replace(tokens)
    tokens.add(usage(2000, 1500, 0.002), [], [])
    tokens.add(usage(2500, 2000, 0.003), [], [])
    assert turn_summary(before, tokens, 4.2) == "4s · 2 calls · in 4,500 (3,500 cached) · out 200 · $0.005000"
    assert turn_summary(tokens, tokens, 1) == ""


def test_token_details_table() -> None:
    assert "No model calls yet." in render(token_details(TokenCounter(), ""))
    tokens = TokenCounter()
    tokens.add(usage(1000, 400, 0.001), [{"role": "user", "content": "hi"}], [])
    text = render(token_details(tokens, "alibaba"))
    assert "Last call, input (estimated)" in text and "Last call, output" in text
    assert "Session  in 1,000 (400 cached) · out 100 · $0.001000" in text
    assert "1 model call, the last one served by alibaba" in text


def test_facts_view_lists_removed_facts_apart() -> None:
    text = render(facts_view([Fact("Port 80"), Fact("Old", removed="wrong"), Fact("Fixing a.py", temporary=True)]))
    assert text.index("Pinned facts") < text.index("Port 80") < text.index("Removed")
    assert "  3. [temporary] Fixing a.py\n" in text
    assert "  2. Old (wrong)\n" in text
    assert "No pinned facts yet" in render(facts_view([]))


def test_memories_view_shows_when_temporary_ones_were_used() -> None:
    memories = [Memory(Fact("Name is Sam"), "2026-12-01", "2026-12-01"), Memory(Fact("Fixing a.py", temporary=True), "2026-12-01", "2026-12-20")]
    text = render(memories_view(memories))
    assert "  1. Name is Sam\n" in text
    assert "  2. [temporary] Fixing a.py (last used 2026-12-20)\n" in text
