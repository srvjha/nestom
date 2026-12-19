from typing import Any

from openai.types.chat import ChatCompletionMessage


def reply(content: str | None = None, *calls: tuple[str, str]) -> ChatCompletionMessage:
    """A model reply. Each call is (tool name, JSON arguments)."""
    tool_calls = [
        {"id": f"call_{name}_{n}", "type": "function", "function": {"name": name, "arguments": args}}
        for n, (name, args) in enumerate(calls)
    ]
    return ChatCompletionMessage.model_validate(
        {"role": "assistant", "content": content, "tool_calls": tool_calls or None}
    )


class FakeLLM:
    """Stands in for the real model: returns the given replies in order and records each request."""

    model = "fake"

    def __init__(self, *replies: ChatCompletionMessage, summary: str = "") -> None:
        self.replies = list(replies)
        self.summary = summary
        self.requests: list[list[Any]] = []
        self.last_input_tokens = 0

    def chat(self, messages: list[Any], tools: list[Any], tool_choice: str = "auto", on_text: Any = None) -> ChatCompletionMessage:
        self.requests.append(list(messages))
        if tool_choice == "none":
            return reply(self.summary)
        message = self.replies.pop(0)
        if on_text and message.content:
            on_text(message.content)
        return message
