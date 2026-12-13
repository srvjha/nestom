import os
from collections.abc import Callable
from typing import Literal

from openai import OpenAI
from openai.types import CompletionUsage
from openai.types.chat import (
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
    ) -> ChatCompletionMessage:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            extra_body=self._provider_preference(),
        )
        self.last_provider = getattr(response, "provider", "") or ""
        if response.usage:
            self.last_input_tokens = response.usage.prompt_tokens
            if self.on_usage:
                self.on_usage(response.usage, messages, tools)
        return response.choices[0].message

    def _provider_preference(self) -> dict:
        if self.model != DEFAULT_MODEL:
            return {}
        return {"provider": {"order": PREFERRED_PROVIDERS}}
