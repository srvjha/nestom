import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

from nestom.facts import COMMAND, Fact, change_facts, change_lines
from nestom.llm import LLM, Messages
from nestom.session import folder_name
from nestom.tools import MAIN_TOOLS

MEMORY_DIR = Path.home() / ".nestom" / "memory"
EXPIRE_AFTER_DAYS = 14

MEMORY_HEADING = "# Memory from earlier chats in this folder"
REMEMBER_PROMPT = """\
This chat is ending. Choose what to remember for future chats in this project folder. Don't continue the task and don't use tools.

{memories}

List only the changes to these memories, one per line:
ADD: <something that stays true: a name, a preference, a convention, a decision and its reason, a fact about the project>
ADD TEMPORARY: <ongoing work that will go out of date: an unfinished task, a bug being fixed>
UPDATE <number>: <the full new text of that memory>
REMOVE <number>: <the reason>
USED: <the numbers of the temporary memories that mattered in this chat>

- Only remember what the user said or decided, their standing preferences, or what a tool result clearly shows, and only if it will still matter in a future chat in this folder.
- Never add your own guesses or conclusions. Never add a summary of this chat. Never add anything about what you can or can't do, or about your tools.
- One detail per memory, with values copied as they appear. Don't add file contents that can be read again.
- If you are not sure something will stay true, use ADD TEMPORARY.
- Use UPDATE only when this chat clearly changes that same memory. Keep every part of it that is still true.
- Use REMOVE only when this chat shows that a memory is wrong, or the user asked to forget it. Unused temporary memories are removed automatically.
- Don't add something that is already remembered, even in different words.
- If nothing should change, write NONE.
"""


@dataclass(frozen=True)
class Memory:
    fact: Fact
    added: str  # ISO dates, like 2026-12-26
    used: str


def today() -> date:
    return date.today()


def memory_file(workspace: Path) -> Path:
    return MEMORY_DIR / f"{folder_name(workspace)}.json"


def load_memories(path: Path) -> list[Memory]:
    """The saved memories, with unused temporary ones expired."""
    if not path.exists():
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [expire(Memory(Fact(**e["fact"]), e["added"], e["used"])) for e in entries]


def save_memories(path: Path, memories: list[Memory]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(m) for m in memories], indent=2), encoding="utf-8")


def expire(memory: Memory) -> Memory:
    """Remove a temporary memory that hasn't been used for EXPIRE_AFTER_DAYS days."""
    fact = memory.fact
    unused_days = (today() - date.fromisoformat(memory.used)).days
    if not fact.temporary or fact.removed is not None or unused_days < EXPIRE_AFTER_DAYS:
        return memory
    return replace(memory, fact=replace(fact, removed=f"not used in {EXPIRE_AFTER_DAYS} days"))


def apply_memory_changes(memories: list[Memory], changes: str) -> tuple[list[Memory], list[str]]:
    """Apply the model's changes, marking added, updated and used memories as used today."""
    facts, used, log = change_facts([memory.fact for memory in memories], changes)
    now = today().isoformat()
    updated = [
        replace(memory, fact=fact, used=now if index in used else memory.used)
        for index, (memory, fact) in enumerate(zip(memories, facts))
    ]
    updated += [Memory(fact, now, now) for fact in facts[len(memories) :]]
    return updated, log


def numbered(memories: list[Memory]) -> str:
    return "\n".join(
        f"{number}. {memory.fact}"
        for number, memory in enumerate(memories, start=1)
        if memory.fact.removed is None
    )


def follows_format(changes: str) -> bool:
    return bool(changes.strip()) and all(COMMAND.match(line) for line in change_lines(changes))


def ask_for_changes(llm: LLM, messages: Messages, memories: list[Memory]) -> str | None:
    """Ask for changes to the memories, or None if the model doesn't write them in the right format."""
    listed = numbered(memories)
    current = f"The current memories:\n{listed}" if listed else "There are no memories yet."
    # Sending the same messages and tools as a normal call lets the provider reuse its cache.
    prompt = REMEMBER_PROMPT.format(memories=current)
    request: Messages = [*messages, {"role": "user", "content": prompt}]
    changes = llm.chat(request, MAIN_TOOLS, tool_choice="none").content or ""
    return changes if follows_format(changes) else None


def describe(log: list[str]) -> str:
    """A short notice like "added 2, updated 1", then each change on its own line."""
    counts = Counter(change.split()[0].rstrip(":") for change in log)
    total = ", ".join(f"{word} {count}" for word, count in counts.items()) or "nothing new"
    return "\n    ".join([total, *log])
