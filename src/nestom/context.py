import json
import re
from typing import Any

from nestom.llm import LLM, Messages
from nestom.tools import TOOLS

MAX_CONTEXT_TOKENS = 250_000
COMPACT_AT_TOKENS = int(MAX_CONTEXT_TOKENS * 0.8)
KEEP_RECENT_TOKENS = 20_000
KEEP_RECENT_TOKENS_MANUAL = 2_000
CHARS_PER_TOKEN = 4
SUMMARY_ATTEMPTS = 2

COMPACTED_LABEL = "[Earlier conversation, compacted]"
COMPACT_PROMPT = """\
This conversation is getting long, so everything above will be replaced by what you write now. Write down what you would need to continue the work. Don't continue the task and don't use tools.

Use exactly these two headings:

# Facts
Bullet points with exact details. Copy names, paths, commands, numbers and error messages exactly as they appear. Include:
- the user's current request and any standing instructions, in their own words
- personal details and preferences the user shared
- decisions and the reasons for them
- files that were read or changed, and what matters in them
- problems that are not solved yet
If the conversation starts with earlier facts, keep all of them and only change the ones that are now wrong. Only include what the conversation says. Don't guess.

# Summary
A short account of what was done and what is left to do.
"""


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


def has_heading(text: str, name: str) -> bool:
    return re.search(rf"^[#* ]+{name}\b", text, re.IGNORECASE | re.MULTILINE) is not None


def summarize(llm: LLM, old_messages: Messages) -> Any | None:
    """Turn old messages into one message with facts and a summary, or None if that fails."""
    # Sending the same messages and tools as a normal call lets the provider reuse its cache.
    request: Messages = [*old_messages, {"role": "user", "content": COMPACT_PROMPT}]
    for _ in range(SUMMARY_ATTEMPTS):
        text = llm.chat(request, TOOLS, tool_choice="none").content or ""
        if has_heading(text, "facts") and has_heading(text, "summary"):
            return {"role": "user", "content": f"{COMPACTED_LABEL}\n\n{text.strip()}"}
    return None
