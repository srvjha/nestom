from typing import Any

import pytest
from openai import OpenAIError
from openai.types.chat import ChatCompletionChunk

from nestom.llm import collect


def chunk(delta: dict[str, Any] | None = None, usage: dict[str, int] | None = None, finish: str | None = None) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate({
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "provider": "SomeProvider",
        "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": usage,
    })


def test_joins_text_thinking_and_split_tool_calls() -> None:
    chunks = [
        chunk({"role": "assistant", "reasoning": "Let me ", "reasoning_details": [{"type": "reasoning.text", "text": "Let me ", "index": 0}]}),
        chunk({"reasoning": "look.", "reasoning_details": [{"type": "reasoning.text", "text": "look.", "index": 0}]}),
        chunk({"content": "Checking"}),
        chunk({"content": " now."}),
        chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"path": '}}]}),
        chunk({"tool_calls": [{"index": 1, "id": "call_2", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"a.txt"}'}}]}, finish="tool_calls"),
        chunk(usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
    ]
    shown: list[str] = []
    message, usage, provider = collect(chunks, shown.append)

    assert shown == ["Checking", " now."]
    assert message.content == "Checking now."
    assert [(c.id, c.function.name, c.function.arguments) for c in message.tool_calls or [] if c.type == "function"] == [
        ("call_1", "read_file", '{"path": "a.txt"}'),
        ("call_2", "list_files", "{}"),
    ]
    saved = message.model_dump(exclude_none=True)
    assert saved["reasoning"] == "Let me look."
    assert saved["reasoning_details"] == [{"type": "reasoning.text", "text": "Let me look.", "index": 0}]
    assert usage and usage.prompt_tokens == 10
    assert provider == "SomeProvider"


def test_a_reply_with_only_text_has_no_tool_calls() -> None:
    message, usage, _ = collect([chunk({"content": "hi"}, finish="stop")])
    assert message.model_dump(exclude_none=True) == {"role": "assistant", "content": "hi"}
    assert usage is None


def test_a_stream_cut_off_halfway_is_an_error() -> None:
    with pytest.raises(OpenAIError, match="closed before the reply finished"):
        collect([chunk({"content": "Half a sen"})])


def test_a_provider_error_partway_is_an_error() -> None:
    with pytest.raises(OpenAIError, match="failed partway"):
        last = chunk({"content": ""}, finish="stop")
        setattr(last.choices[0], "finish_reason", "error")  # OpenRouter sends this, the SDK types don't list it
        collect([chunk({"content": "Half a sen"}), last])
