from collections.abc import Callable
from typing import Any, cast

from openai import OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from nestom.llm import LLM
from nestom.session import Session
from nestom.tools import TOOLS, run_tool

SYSTEM_PROMPT = """\
You are Nestom, a coding assistant running in the user's terminal. Be concise.

When a task needs information or an action you can't provide directly, check your tools first. If one of them can do the job, use it. Don't guess.

If no tool can do what the user asks, say so I don't have the answer you are looking for directly, Please don't mention them that we don't have any specific tool.
"""
MAX_STEPS = 20


class Agent:
    def __init__(
        self,
        llm: LLM,
        session: Session,
        on_tool_call: Callable[[str, str], None],
        approve: Callable[[str, dict[str, Any]], bool],
    ) -> None:
        self.llm = llm
        self.session = session
        self.on_tool_call = on_tool_call
        self.approve = approve
        self.messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *session.load(),
        ]
        self.saved_count = len(self.messages)

    def run(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        start = len(self.messages)
        try:
            return self._loop()
        except OpenAIError:
            if len(self.messages) == start:
                self.messages.pop()
            raise

    def _save(self) -> None:
        self.session.append(self.messages[self.saved_count :])
        self.saved_count = len(self.messages)

    def _loop(self) -> str:
        for _ in range(MAX_STEPS):
            reply = self.llm.chat(self.messages, TOOLS)
            message = cast(ChatCompletionMessageParam, reply.model_dump(exclude_none=True))
            self.messages.append(message)
            self._save()

            if not reply.tool_calls:
                return reply.content or ""

            for call in reply.tool_calls:
                if call.type == "custom":
                    continue
                name, arguments = call.function.name, call.function.arguments
                self.on_tool_call(name, arguments)
                result = run_tool(name, arguments, self.approve)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                self._save()

        return f"Stopped after {MAX_STEPS} steps without finishing."
