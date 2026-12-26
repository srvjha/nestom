import json
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from openai.types import CompletionUsage
from openai.types.completion_usage import PromptTokensDetails
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.application import create_app_session
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console, RenderableType

from nestom.approvals import (
    Approvals,
    command_preview,
    delete_preview,
    diff_lines,
    diff_view,
    edit_preview,
    new_file_preview,
    preview,
    read_current,
    write_preview,
)
from nestom.facts import Fact
from nestom.memory import Memory
from nestom.prompt import CommandCompleter, ask_choice, suggestions
from nestom.tokens import TokenCounter
from nestom.views import (
    facts_view,
    help_view,
    key_argument,
    memories_view,
    one_line,
    result_summary,
    short,
    split_finished,
    token_details,
    tool_call_line,
    tool_result_line,
    toolbar_text,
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


def test_always_allows_that_tool_for_the_rest_of_the_run() -> None:
    answers = iter(["a", "n"])
    asked: list[str] = []

    def ask(name: str, args: dict[str, Any]) -> str:
        asked.append(name)
        return next(answers)

    approve = Approvals(ask)
    assert approve("edit_file", {}) and approve("edit_file", {})
    assert not approve("run_command", {})
    assert asked == ["edit_file", "run_command"]


def test_yes_and_no_are_asked_every_time() -> None:
    answers = iter(["y", "n", "y"])
    approve = Approvals(lambda name, args: next(answers))
    assert [approve("delete_file", {}) for _ in range(3)] == [True, False, True]
    assert approve.always == set()


@pytest.mark.parametrize(("keys", "expected"), [("y", "y"), ("A", "a"), ("n", "n"), ("\r", "n"), ("xzy", "y"), ("\x04", "n")])
def test_choice_takes_one_key(keys: str, expected: str) -> None:
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text(keys)
        assert ask_choice("Allow?") == expected


def test_ctrl_c_during_a_choice_stops_the_task() -> None:
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text("\x03")
        with pytest.raises(KeyboardInterrupt):
            ask_choice("Allow?")


def test_diff_lines_skip_the_file_header() -> None:
    assert diff_lines("a\nb\nc\n", "a\nB\nc\n") == ["@@ -1,3 +1,3 @@", " a", "-b", "+B", " c"]


def test_edit_preview_uses_real_line_numbers(isolated: Path) -> None:
    current = "".join(f"line {n}\n" for n in range(1, 11))
    text = render(edit_preview("a.py", current, "line 7\n", "line seven\n"))
    assert "a.py" in text
    assert "@@ -5,5 +5,5 @@" in text and "-line 7" in text and "+line seven" in text


def test_edit_preview_without_a_single_match_diffs_the_texts() -> None:
    text = render(edit_preview("a.py", None, "old\n", "new\n"))
    assert "@@ -1 +1 @@" in text and "-old" in text and "+new" in text


def test_long_diffs_are_cut() -> None:
    text = diff_view(diff_lines("", "".join(f"{n}\n" for n in range(100))))
    assert text.plain.count("\n+") == 39 and text.plain.endswith("… 61 more lines")


def test_diff_colours() -> None:
    text = diff_view(["@@ -1 +1 @@", "-old", "+new", " same"])
    assert [(text.plain[span.start : span.end], span.style) for span in text.spans] == [
        ("@@ -1 +1 @@\n", "dim"),
        ("-old\n", "red"),
        ("+new\n", "green"),
    ]


def test_write_preview() -> None:
    assert "new file, 2 lines" in render(write_preview("a.py", None, "x = 1\ny = 2\n"))
    changed = render(write_preview("a.py", "x = 1\n", "x = 2\n"))
    assert "-x = 1" in changed and "+x = 2" in changed and "replaces the whole file" in changed
    assert "no changes" in render(write_preview("a.py", "same\n", "same\n"))


def test_new_file_preview_shows_only_the_start() -> None:
    text = render(new_file_preview("a.py", "".join(f"x{n} = {n}\n" for n in range(20))))
    assert "new file, 20 lines" in text
    assert "x11 = 11" in text and "x12 = 12" not in text and "… 8 more lines" in text


def test_delete_and_command_previews() -> None:
    assert render(delete_preview("a.py", "one\ntwo\n")) == "Deletes a.py (2 lines)\n"
    assert render(delete_preview("gone.py", None)) == "Deletes gone.py\n"
    assert "uv run pytest -q" in render(command_preview("uv run pytest -q"))


def test_preview_reads_odd_arguments_without_crashing() -> None:
    assert "@@" in render(preview("edit_file", {"path": 3, "old_text": "a"}, None))
    assert render(preview("run_command", {}, None))


def test_read_current(isolated: Path) -> None:
    (isolated / "a.txt").write_text("hi")
    assert read_current("a.txt") == "hi"
    assert read_current("missing.txt") is None
    assert read_current("../outside.txt") is None


def test_help_lists_every_command_and_key() -> None:
    text = render(help_view(), width=120)
    for command in ["/help", "/tokens", "/facts", "/compact", "/memory", "/remember", "/exit"]:
        assert command in text
    for key in ["Enter", "Esc then Enter", "Ctrl+C", "Ctrl+D", "n or Enter"]:
        assert key in text
