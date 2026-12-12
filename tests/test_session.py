from pathlib import Path

from nestom.facts import Fact
from nestom.session import CLOSED_REASON, Session


def test_saves_and_loads_messages(isolated: Path) -> None:
    session = Session.new(isolated)
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    session.append(messages)
    assert session.load() == (messages, [])
    assert session.title == "hi"


def test_compaction_keeps_the_full_history_but_loads_the_short_version(isolated: Path) -> None:
    session = Session.new(isolated)
    session.append([{"role": "user", "content": f"message {n}"} for n in range(5)])
    session.append_compaction([Fact("Name is Sam")], "A summary", kept=2)
    messages, facts = session.load()
    assert facts == [Fact("Name is Sam")]
    assert "1. Name is Sam" in messages[0]["content"] and "A summary" in messages[0]["content"]
    assert [m["content"] for m in messages[1:]] == ["message 3", "message 4"]
    assert len(session.path.read_text().splitlines()) == 6


def test_closing_during_a_tool_call_is_repaired_on_load(isolated: Path) -> None:
    session = Session.new(isolated)
    calls = [{"id": i, "function": {"name": "read_file", "arguments": "{}"}} for i in ("a", "b")]
    session.append([
        {"role": "user", "content": "read two files"},
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "a", "content": "done"},
    ])
    messages, _ = session.load()
    assert messages[-1] == {"role": "tool", "tool_call_id": "b", "content": CLOSED_REASON}
    assert session.load()[0] == messages


def test_each_folder_has_its_own_sessions(isolated: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    Session.new(isolated).append([{"role": "user", "content": "here"}])
    assert Session.all(other) == []
    assert [s.title for s in Session.all(isolated)] == ["here"]
