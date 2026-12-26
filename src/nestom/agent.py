import json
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
from nestom.memory import (
    MEMORY_HEADING,
    Memory,
    apply_memory_changes,
    ask_for_changes,
    describe,
    load_memories,
    memory_file,
    numbered,
    save_memories,
)
from nestom.session import Session, unanswered_tool_calls
from nestom.tools import MAIN_TOOLS, TOOLS, WORKSPACE, run_tool

SYSTEM_PROMPT = f"""\
You are Nestom, a coding assistant running in the user's terminal. Be concise.

When a task needs information or an action you can't provide directly, check your tools first. If one of them can do the job, use it. Don't guess.

If no tool can do what the user asks, say so I don't have the answer you are looking for directly, Please don't mention them that we don't have any specific tool.

The project folder is {WORKSPACE}. Tool paths are relative to it.
"""
HELPER_PROMPT = f"""\
You are a helper for Nestom, a coding assistant running in the user's terminal. Nestom gave you one task. Do it with your tools, then end with a concise final answer that contains what Nestom asked for. Nestom sees only that final answer, not your tool calls.

The project folder is {WORKSPACE}. Tool paths are relative to it.
"""
MAX_STEPS = 20
STOPPED_REASON = "Stopped by the user, so this may not have finished."


def with_memories(prompt: str, memories: list[Memory]) -> str:
    """The system prompt, with the memories from earlier chats if there are any."""
    listed = numbered(memories)
    return f"{prompt}\n{MEMORY_HEADING}\n{listed}\n" if listed else prompt


class Agent:
    system_prompt = SYSTEM_PROMPT
    tools = MAIN_TOOLS

    def __init__(
        self,
        llm: LLM,
        session: Session | None,
        on_tool_call: Callable[[str, str], None],
        approve: Callable[[str, dict[str, Any]], bool],
        on_notice: Callable[[str], None],
        on_text: Callable[[str], None],
        on_helper_tool_call: Callable[[str, str], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
        on_helper_tool_result: Callable[[str, str], None] | None = None,
    ) -> None:
        self.llm = llm
        self.session = session  # None means nothing is saved or compacted, as for a helper
        self.on_tool_call = on_tool_call
        self.approve = approve
        self.on_notice = on_notice
        self.on_text = on_text
        self.on_helper_tool_call = on_helper_tool_call or on_tool_call
        self.on_tool_result = on_tool_result or (lambda name, result: None)
        self.on_helper_tool_result = on_helper_tool_result or self.on_tool_result
        self.memory_path = memory_file(WORKSPACE)
        saved_messages, self.facts = session.load() if session else ([], [])
        # Built once, so the start of every request stays the same and the provider can cache it.
        prompt = with_memories(self.system_prompt, load_memories(self.memory_path)) if session else self.system_prompt
        self.messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": prompt},
            *saved_messages,
        ]
        self.saved_count = len(self.messages)
        self.known_tokens = 0  # exact size of the first known_count messages
        self.known_count = 0
        self.needs_remembering = False

    def run(self, user_input: str) -> str:
        self.needs_remembering = True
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
        if self.session:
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
        if self.session:
            self.session.append_compaction(facts, summary, kept=len(recent) - unsaved)
        self.facts = facts
        self.messages = [self.messages[0], compacted, *recent]
        self.saved_count = len(self.messages) - unsaved
        self.known_tokens = self.known_count = 0
        lines = [f"Compacted {len(new_messages)} older messages: ~{before:,} -> ~{after:,} tokens."]
        return "\n    ".join(lines + [f"fact {change}" for change in log])

    def remember(self) -> str:
        """Save what future chats in this folder should know. Returns a short notice."""
        if len(self.messages) == 1:
            return "Nothing to remember yet."
        memories = load_memories(self.memory_path)
        try:
            changes = ask_for_changes(self.llm, self.messages, memories)
        except OpenAIError as error:
            return f"Saving failed, so nothing was changed: {error}"
        if changes is None:
            return "Saving failed, so nothing was changed: the model didn't write changes in the right format."

        updated, log = apply_memory_changes(memories, changes)
        if updated != memories:
            save_memories(self.memory_path, updated)
        self.needs_remembering = False
        return describe(log)

    def _loop(self) -> str:
        for _ in range(MAX_STEPS):
            if self.session and self.context_tokens() >= COMPACT_AT_TOKENS:
                self.on_notice(f"Context is at ~{self.context_tokens():,} tokens, compacting...")
                self.on_notice(self.compact(KEEP_RECENT_TOKENS))

            reply = self.llm.chat(self.messages, self.tools, on_text=self.on_text)
            if self.llm.last_input_tokens:
                self.known_tokens, self.known_count = self.llm.last_input_tokens, len(self.messages)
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
                result = self._run_tool(name, arguments)
                self.on_tool_result(name, result)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                self._save()

        return self._stopped()

    def _stopped(self) -> str:
        stopped = f"Stopped after {MAX_STEPS} steps without finishing."
        self.on_notice(stopped)
        return stopped

    def _run_tool(self, name: str, arguments: str) -> str:
        if name == "delegate_task":
            return self._delegate(arguments)
        return run_tool(name, arguments, self.approve)

    def _delegate(self, arguments: str) -> str:
        """Run a task in a fresh helper agent and return only its final answer."""
        try:
            task = json.loads(arguments or "{}")["task"]
        except (ValueError, TypeError, KeyError):
            task = None
        if not isinstance(task, str) or not task.strip():
            return "Error: delegate_task needs a task, written as text."
        helper = Helper(self.llm, self.on_helper_tool_call, self.approve, self.on_helper_tool_result)
        try:
            return helper.run(task)
        except OpenAIError as error:
            return f"Error: the helper failed, so the task wasn't finished: {error}"


class Helper(Agent):
    """A fresh agent for one delegated task. It isn't saved, doesn't compact and can't delegate."""

    system_prompt = HELPER_PROMPT
    tools = TOOLS

    def __init__(
        self,
        llm: LLM,
        on_tool_call: Callable[[str, str], None],
        approve: Callable[[str, dict[str, Any]], bool],
        on_tool_result: Callable[[str, str], None] | None = None,
    ) -> None:
        super().__init__(
            llm,
            None,
            on_tool_call,
            approve,
            on_notice=lambda text: None,
            on_text=lambda text: None,
            on_tool_result=on_tool_result,
        )

    def _run_tool(self, name: str, arguments: str) -> str:
        return run_tool(name, arguments, self.approve)

    def _stopped(self) -> str:
        notes = [m.get("content") for m in self.messages if m["role"] == "assistant"]
        written = "\n".join(note for note in notes if isinstance(note, str) and note)
        return f"The helper stopped after {MAX_STEPS} steps without finishing. Its notes so far:\n{written or '(none)'}"
