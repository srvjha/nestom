import json
import re
from typing import Any

from nestom.facts import Fact
from nestom.llm import LLM, Messages
from nestom.tools import MAIN_TOOLS

MAX_CONTEXT_TOKENS = 250_000
COMPACT_AT_TOKENS = int(MAX_CONTEXT_TOKENS * 0.8)
KEEP_RECENT_TOKENS = 20_000
KEEP_RECENT_TOKENS_MANUAL = 2_000
CHARS_PER_TOKEN = 4
SUMMARY_ATTEMPTS = 2

COMPACTED_LABEL = "[Earlier conversation, compacted]"
COMPACT_PROMPT = """\
This conversation is getting long, so everything above will be replaced by the pinned facts and a summary. Don't continue the task and don't use tools.

Use exactly these two headings:

# Facts
List only the changes to the pinned facts. If there are pinned facts at the start of the conversation, they are numbered and are kept automatically, so don't repeat them. Write one change per line:
ADD: <a new fact that stays true: names, preferences, standing instructions, decisions and their reasons>
ADD TEMPORARY: <a new fact about current work that will go out of date: an open problem, a file being worked on, a value used only for now>
UPDATE <number>: <the full new text of that fact>
REMOVE <number>: <the reason>
USED: <the numbers of all temporary facts that mattered in the messages after the pinned facts>

- Only add what the user said or decided, or what a tool result clearly shows. Never add your own guesses or conclusions.
- Only add exact details needed later, one detail per fact, with values copied as they appear. Don't add file contents that can be read again, or questions that were already answered.
- If you are not sure a fact is temporary, use ADD.
- Use UPDATE only when the conversation clearly changes that same fact, for example when the user switches to a different choice. Keep every part of the old fact that is still true. If you are not sure it is the same fact, use ADD.
- Use REMOVE only when the conversation shows that a fact is wrong, or the user asked to forget it. Remove something the user said only if the user took it back. Never remove a fact because it is unverified, old or not used; unused temporary facts are removed automatically.
- Don't add a fact that is already pinned, even in different words.
- If nothing changed, write NONE.

# Summary
A short account of everything so far, including any earlier summary: what was done, what is left to do, and the user's current request in their own words. Leave out anything the user asked to forget.
"""
SECTIONS = re.compile(
    r"^(?:#+ *|\*\*)facts\b[^\n]*\n(.*?)^(?:#+ *|\*\*)summary\b[^\n]*\n(.*)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def estimate_tokens(messages: list[Any]) -> int:
    return sum(len(json.dumps(message, ensure_ascii=False)) for message in messages) // CHARS_PER_TOKEN


def is_compacted(message: Any) -> bool:
    return (message.get("content") or "").startswith(COMPACTED_LABEL)


def find_cut(messages: list[Any], keep_tokens: int) -> int:
    """Index of the first recent message to keep. Never separates a tool call from its results."""
    cut = len(messages)
    while cut > 1 and estimate_tokens(messages[cut - 1 :]) <= keep_tokens:
        cut -= 1
    while cut < len(messages) and messages[cut]["role"] == "tool":
        cut += 1
    if cut == len(messages):
        cut -= 1
        while messages[cut]["role"] == "tool":
            cut -= 1
    return cut


def compacted_message(facts: list[Fact], summary: str) -> Any:
    pinned = "\n".join(
        f"{number}. {fact}" for number, fact in enumerate(facts, start=1) if fact.removed is None
    )
    content = f"{COMPACTED_LABEL}\n\n# Pinned facts\n{pinned}\n\n# Summary\n{summary}"
    return {"role": "user", "content": content}


def summarize(llm: LLM, old_messages: Messages) -> tuple[str, str] | None:
    """Ask for changes to the facts and a new summary, or None if the model doesn't write them."""
    # Sending the same messages and tools as a normal call lets the provider reuse its cache.
    request: Messages = [*old_messages, {"role": "user", "content": COMPACT_PROMPT}]
    for _ in range(SUMMARY_ATTEMPTS):
        match = SECTIONS.search(llm.chat(request, MAIN_TOOLS, tool_choice="none").content or "")
        if match and match[2].strip():
            return match[1], match[2].strip()
    return None
