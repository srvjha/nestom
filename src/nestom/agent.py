from collections.abc import Callable
from typing import cast

from openai import OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from nestom.llm import LLM
from nestom.tools import TOOLS, run_tool

SYSTEM_PROMPT = """\
You are Nestom, a coding assistant running in the user's terminal. Be concise.

When a task needs information or an action you can't provide directly, check your tools first. If one of them can do the job, use it. Don't guess.

If no tool can do what the user asks, say so I don't have the answer you are looking for directly, Please don't mention them that we don't have any specific tool.
"""
MAX_STEPS = 20


class Agent:
    def __init__(self, llm: LLM, on_tool_call: Callable[[str, str], None]) -> None:
        self.llm = llm
        self.on_tool_call = on_tool_call
        self.messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

    def run(self, user_input: str) -> str:
        start = len(self.messages)
        self.messages.append({"role": "user", "content": user_input})
        try:
            return self._loop()
        except OpenAIError:
            del self.messages[start:]
            raise

    def _loop(self) -> str:
        for _ in range(MAX_STEPS):
            reply = self.llm.chat(self.messages, TOOLS)
            message = cast(ChatCompletionMessageParam, reply.model_dump(exclude_none=True))
            self.messages.append(message)

            if not reply.tool_calls:
                return reply.content or ""

            for call in reply.tool_calls:
                if call.type == "custom":
                    continue
                name, arguments = call.function.name, call.function.arguments
                self.on_tool_call(name, arguments)
                self.messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": run_tool(name, arguments)}
                )

        return f"Stopped after {MAX_STEPS} steps without finishing."
