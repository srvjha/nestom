import random
from typing import Any, cast

from nestom.context import SECTIONS, find_cut, summarize
from fakes import FakeLLM


def assert_tool_calls_complete(messages: list[dict]) -> None:
    waiting: set[str] = set()
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] in waiting, "a tool result lost its call"
            waiting.discard(message["tool_call_id"])
        else:
            assert not waiting, "a tool call lost its result"
            waiting = {call["id"] for call in message.get("tool_calls", [])}


def random_chat(rng: random.Random) -> list[dict]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": "s" * 400}]
    for turn in range(rng.randint(1, 8)):
        messages.append({"role": "user", "content": "u" * rng.randint(1, 3000)})
        for step in range(rng.randint(0, 3)):
            ids = [f"{turn}-{step}-{n}" for n in range(rng.randint(1, 3))]
            calls = [{"id": i, "function": {"name": "read_file", "arguments": "{}"}} for i in ids]
            messages.append({"role": "assistant", "tool_calls": calls})
            messages += [{"role": "tool", "tool_call_id": i, "content": "r" * rng.randint(1, 9000)} for i in ids]
        if rng.random() < 0.8:
            messages.append({"role": "assistant", "content": "a" * rng.randint(1, 900)})
    return messages


def test_cut_never_separates_a_tool_call_from_its_result() -> None:
    rng = random.Random(1)
    for _ in range(2000):
        messages = random_chat(rng)
        cut = find_cut(messages, rng.choice([0, 200, 2000, 20000]))
        assert 1 <= cut < len(messages)
        assert_tool_calls_complete(messages[1:cut])
        assert_tool_calls_complete(messages[cut:])


def test_reads_both_sections_in_different_heading_styles() -> None:
    for text in ["# Facts\nADD: x\n# Summary\nDone", "## FACTS:\nADD: x\n**Summary**\nDone"]:
        match = SECTIONS.search(text)
        assert match and match[1].strip() == "ADD: x" and match[2].strip() == "Done"


def test_summarize_gives_up_without_both_sections() -> None:
    assert summarize(cast(Any, FakeLLM(summary="no headings here")), []) is None
    assert summarize(cast(Any, FakeLLM(summary="# Facts\nADD: x\n# Summary\nDone")), []) == ("ADD: x\n", "Done")
