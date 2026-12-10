import os
from collections.abc import Callable

from openai import OpenAI
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)

OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen4-35b-a3b"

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
        self.client = OpenAI(base_url=OPENROUTER_URL, api_key=api_key)

    def chat(
        self,
        messages: Messages,
        tools: Tools,
    ) -> ChatCompletionMessage:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
        )
        if self.on_usage and response.usage:
            self.on_usage(response.usage, messages, tools)
        return response.choices[0].message
