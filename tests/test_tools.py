import json
import time
from pathlib import Path

import pytest

from nestom import tools
from nestom.tools import run_tool


def allow(name: str, args: dict) -> bool:
    return True


def deny(name: str, args: dict) -> bool:
    return False


def call(name: str, approve=allow, **args) -> str:
    return run_tool(name, json.dumps(args), approve)


def test_reads_and_lists_files(isolated: Path) -> None:
    (isolated / "a.txt").write_text("hello")
    (isolated / "sub").mkdir()
    assert call("read_file", path="a.txt") == "hello"
    assert call("list_files") == "a.txt\nsub/"


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/hosts", "sub/../../outside.txt"])
def test_blocks_paths_outside_the_workspace(path: str) -> None:
    assert "outside the workspace" in call("read_file", path=path)
    assert "outside the workspace" in call("create_file", path=path, content="x")


def test_create_file_never_overwrites(isolated: Path) -> None:
    assert call("create_file", path="new/a.txt", content="one") == "Created new/a.txt"
    assert "already exists" in call("create_file", path="new/a.txt", content="two")
    assert (isolated / "new/a.txt").read_text() == "one"


def test_edit_file_needs_exactly_one_match(isolated: Path) -> None:
    (isolated / "a.txt").write_text("aa b")
    assert "found 2 matches" in call("edit_file", path="a.txt", old_text="a", new_text="x")
    assert "found 0 matches" in call("edit_file", path="a.txt", old_text="zz", new_text="x")
    assert call("edit_file", path="a.txt", old_text="b", new_text="c") == "Edited a.txt"
    assert (isolated / "a.txt").read_text() == "aa c"


def test_edit_keeps_windows_line_endings(isolated: Path) -> None:
    (isolated / "a.txt").write_bytes(b"one\r\ntwo\r\n")
    call("edit_file", path="a.txt", old_text="two", new_text="three")
    assert (isolated / "a.txt").read_bytes() == b"one\r\nthree\r\n"


def test_declined_changes_do_nothing(isolated: Path) -> None:
    (isolated / "a.txt").write_text("keep")
    assert "declined" in call("delete_file", deny, path="a.txt")
    assert "declined" in call("write_file", deny, path="a.txt", content="gone")
    assert "declined" in call("run_command", deny, command="touch b.txt")
    assert (isolated / "a.txt").read_text() == "keep"
    assert not (isolated / "b.txt").exists()


def test_bad_requests_become_errors_for_the_model() -> None:
    assert call("rm_everything") == "Error: unknown tool rm_everything"
    assert run_tool("read_file", "{not json", allow).startswith("Error:")
    assert run_tool("read_file", "[1]", allow) == "Error: arguments must be a JSON object"
    assert "missing 1 required" in call("read_file")


def test_run_command_returns_output_and_exit_code() -> None:
    assert call("run_command", command="echo hi; echo oops >&2; exit 3") == "[exit code 3]\nhi\noops\n"


def test_run_command_stops_after_the_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "COMMAND_TIMEOUT", 1)
    start = time.monotonic()
    assert call("run_command", command="echo start; sleep 30") == "[stopped after 1 seconds]\nstart\n"
    assert time.monotonic() - start < 5, "the command's child processes kept running"


def test_long_output_keeps_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "MAX_COMMAND_CHARS", 20)
    result = call("run_command", command="seq 1 1000")
    assert "showing the last 20 characters" in result
    assert result.endswith("1000\n")


def test_every_tool_has_a_description() -> None:
    assert {tool["function"]["name"] for tool in tools.TOOLS} == set(tools.FUNCTIONS)
