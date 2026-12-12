from collections.abc import Callable
from typing import Any, cast

from openai import OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from nestom.context import (
    COMPACT_AT_TOKENS,
    KEEP_RECENT_TOKENS,
    KEEP_RECENT_TOKENS_MANUAL,
    compacted_message,
    estimate_tokens,
    find_cut,
    is_compacted,
    summarize,
)
from nestom.facts import apply_changes
from nestom.llm import LLM
from nestom.session import Session, unanswered_tool_calls
from nestom.tools import TOOLS, WORKSPACE, run_tool

SYSTEM_PROMPT = f"""\
You are Nestom, a coding assistant running in the user's terminal. Be concise.

When a task needs information or an action you can't provide directly, check your tools first. If one of them can do the job, use it. Don't guess.

If no tool can do what the user asks, say so I don't have the answer you are looking for directly, Please don't mention them that we don't have any specific tool.

The project folder is {WORKSPACE}. Tool paths are relative to it.
"""
MAX_STEPS = 20
STOPPED_REASON = "Stopped by the user, so this may not have finished."


class Agent:
    def __init__(
        self,
        llm: LLM,
        session: Session,
        on_tool_call: Callable[[str, str], None],
        approve: Callable[[str, dict[str, Any]], bool],
        on_notice: Callable[[str], None],
        on_progress: Callable[[str], None],
    ) -> None:
        self.llm = llm
        self.session = session
        self.on_tool_call = on_tool_call
        self.approve = approve
        self.on_notice = on_notice
        self.on_progress = on_progress
        saved_messages, self.facts = session.load()
        self.messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *saved_messages,
        ]
        self.saved_count = len(self.messages)
        self.known_tokens = 0  # exact size of the first known_count messages
        self.known_count = 0

    def run(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        try:
            return self._loop()
        except OpenAIError:
            if self.saved_count < len(self.messages):
                self.messages.pop()
            raise
        except KeyboardInterrupt:
            self.messages += unanswered_tool_calls(self.messages, STOPPED_REASON)
            self.messages.append({"role": "user", "content": "[I stopped this request before it finished.]"})
            self._save()
            raise

    def _save(self) -> None:
        self.session.append(self.messages[self.saved_count :])
        self.saved_count = len(self.messages)

    def context_tokens(self) -> int:
        return self.known_tokens + estimate_tokens(self.messages[self.known_count :])

    def compact(self, keep_tokens: int = KEEP_RECENT_TOKENS_MANUAL) -> str:
        cut = find_cut(self.messages, keep_tokens)
        old, recent = self.messages[:cut], self.messages[cut:]
        new_messages = [m for m in old[1:] if not is_compacted(m)]
        if not new_messages:
            return "Nothing to compact yet."

        try:
            result = summarize(self.llm, old)
        except OpenAIError as error:
            return f"Compacting failed, so nothing was changed: {error}"
        if result is None:
            return "Compacting failed, so nothing was changed: the model didn't write facts and a summary."

        changes, summary = result
        facts, log = apply_changes(self.facts, changes)
        compacted = compacted_message(facts, summary)
        before, after = estimate_tokens(old[1:]), estimate_tokens([compacted])
        if after >= before:
            return "Nothing was changed: these messages are already short."

        unsaved = len(self.messages) - self.saved_count
        self.session.append_compaction(facts, summary, kept=len(recent) - unsaved)
        self.facts = facts
        self.messages = [self.messages[0], compacted, *recent]
        self.saved_count = len(self.messages) - unsaved
        self.known_tokens = self.known_count = 0
        lines = [f"Compacted {len(new_messages)} older messages: ~{before:,} -> ~{after:,} tokens."]
        return "\n    ".join(lines + [f"fact {change}" for change in log])

    def _loop(self) -> str:
        for _ in range(MAX_STEPS):
            if self.context_tokens() >= COMPACT_AT_TOKENS:
                self.on_notice(f"Context is at ~{self.context_tokens():,} tokens, compacting...")
                self.on_notice(self.compact(KEEP_RECENT_TOKENS))

            reply = self.llm.chat(self.messages, TOOLS)
            self.known_tokens, self.known_count = self.llm.last_input_tokens, len(self.messages)
            message = cast(ChatCompletionMessageParam, reply.model_dump(exclude_none=True))
            self.messages.append(message)
            self._save()

            if not reply.tool_calls:
                return reply.content or ""
            if reply.content and reply.content.strip():
                self.on_progress(reply.content.strip())

            for call in reply.tool_calls:
                if call.type == "custom":
                    continue
                name, arguments = call.function.name, call.function.arguments
                self.on_tool_call(name, arguments)
                result = run_tool(name, arguments, self.approve)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                self._save()

        return f"Stopped after {MAX_STEPS} steps without finishing."
