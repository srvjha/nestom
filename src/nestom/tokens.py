import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from openai.types import CompletionUsage

from nestom.context import CHARS_PER_TOKEN, is_compacted


@dataclass
class TokenCounter:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    calls: int = 0
    last_input: dict[str, int] = field(default_factory=dict)
    last_output: dict[str, int] = field(default_factory=dict)

    def add(self, usage: CompletionUsage, messages: Sequence[Any], tools: Sequence[Any]) -> None:
        self.input_tokens += usage.prompt_tokens
        self.cached_tokens += cached_tokens(usage)
        self.output_tokens += usage.completion_tokens
        self.cost += getattr(usage, "cost", None) or 0.0  # only OpenRouter sends cost
        self.calls += 1
        self.last_input = input_breakdown(usage, messages, tools)
        self.last_output = output_breakdown(usage)


def cached_tokens(usage: CompletionUsage) -> int:
    details = usage.prompt_tokens_details
    return (details.cached_tokens if details else None) or 0


TOKENS_PER_MESSAGE = 6  # the chat template wraps every message in role markers


def input_breakdown(
    usage: CompletionUsage, messages: Sequence[Any], tools: Sequence[Any]
) -> dict[str, int]:
    """Estimate each part's share of the input from its text length. The API only gives a total."""
    sizes = {
        "system prompt": 0,
        "tool descriptions": len(json.dumps(tools)),
        "facts and summary": 0,
        "your messages": 0,
        "nestom's replies": 0,
        "nestom's thinking": 0,
        "tool calls": 0,
        "tool results": 0,
    }
    labels = {
        "system": "system prompt",
        "user": "your messages",
        "assistant": "nestom's replies",
        "tool": "tool results",
    }
    for message in messages:
        content = message.get("content") or ""
        label = "facts and summary" if is_compacted(message) else labels[message["role"]]
        sizes[label] += len(content) + TOKENS_PER_MESSAGE * CHARS_PER_TOKEN
        sizes["nestom's thinking"] += len(message.get("reasoning") or "")
        for call in message.get("tool_calls") or []:
            sizes["tool calls"] += len(json.dumps(call["function"]))

    total = sum(sizes.values())
    return {
        label: round(usage.prompt_tokens * size / total) for label, size in sizes.items() if size
    }


def output_breakdown(usage: CompletionUsage) -> dict[str, int]:
    details = usage.completion_tokens_details
    thinking = (details.reasoning_tokens if details else None) or 0
    return {"thinking": thinking, "reply or tool call": usage.completion_tokens - thinking}
