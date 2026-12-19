import os
from collections.abc import Callable, Iterable
from typing import Any, Literal

from openai import OpenAI, OpenAIError
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)

OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen4-35b-a3b"
# Providers for DEFAULT_MODEL that cache well, cheapest first. Staying on one provider
# keeps its cache; OpenRouter falls back to others if all of these are down.
PREFERRED_PROVIDERS = ["primeintellect/flex", "alibaba", "featherless/bf16"]

Messages = list[ChatCompletionMessageParam]
Tools = list[ChatCompletionToolParam]


class LLM:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        on_usage: Callable[[CompletionUsage, Messages, Tools], None] | None = None,
    ) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")

        self.model = model
        self.on_usage = on_usage
        self.last_input_tokens = 0
        self.last_provider = ""
        self.client = OpenAI(base_url=OPENROUTER_URL, api_key=api_key)

    def chat(
        self,
        messages: Messages,
        tools: Tools,
        tool_choice: Literal["auto", "none"] = "auto",
        on_text: Callable[[str], None] | None = None,
    ) -> ChatCompletionMessage:
        with self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=self._provider_preference(),
        ) as stream:
            message, usage, self.last_provider = collect(stream, on_text)
        if usage:
            self.last_input_tokens = usage.prompt_tokens
            if self.on_usage:
                self.on_usage(usage, messages, tools)
        return message

    def _provider_preference(self) -> dict:
        if self.model != DEFAULT_MODEL:
            return {}
        return {"provider": {"order": PREFERRED_PROVIDERS}}


def collect(
    chunks: Iterable[ChatCompletionChunk], on_text: Callable[[str], None] | None = None
) -> tuple[ChatCompletionMessage, CompletionUsage | None, str]:
    """Join streamed chunks into one message, passing reply text to on_text as it arrives."""
    content: list[str] = []
    reasoning: list[str] = []
    details: dict[int, dict[str, Any]] = {}
    calls: dict[int, dict[str, Any]] = {}
    usage = None
    provider = ""
    finish_reason = None

    for chunk in chunks:
        provider = getattr(chunk, "provider", None) or provider
        usage = chunk.usage or usage
        if not chunk.choices:
            continue
        finish_reason = chunk.choices[0].finish_reason or finish_reason
        delta = chunk.choices[0].delta
        if delta.content:
            content.append(delta.content)
            if on_text:
                on_text(delta.content)
        reasoning.append(getattr(delta, "reasoning", None) or "")
        for part in getattr(delta, "reasoning_details", None) or []:
            joined = details.setdefault(part.get("index", 0), {})
            text = joined.get("text", "") + (part.get("text") or "")
            joined.update({k: v for k, v in part.items() if v is not None})
            joined["text"] = text
        for part in delta.tool_calls or []:
            call = calls.setdefault(part.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call["id"] = part.id or call["id"]
            if part.function:
                call["function"]["name"] += part.function.name or ""
                call["function"]["arguments"] += part.function.arguments or ""

    if finish_reason is None:
        raise OpenAIError("The connection closed before the reply finished. Nothing was saved, try again.")
    if finish_reason == "error":
        raise OpenAIError("The provider failed partway through the reply. Nothing was saved, try again.")
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    if any(reasoning):
        message["reasoning"] = "".join(reasoning)
    if details:
        message["reasoning_details"] = [details[index] for index in sorted(details)]
    return ChatCompletionMessage.model_validate(message), usage, provider
