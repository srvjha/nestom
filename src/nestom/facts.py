import re
from dataclasses import dataclass, replace

EXPIRE_AFTER_COMPACTIONS = 5
TEMPORARY_LABEL = "[temporary] "

# Models sometimes add bullets or bold, so allow "- **UPDATE 3:** text" as well as "UPDATE 3: text".
COMMAND = re.compile(
    r"^\**(ADD|UPDATE|REMOVE|USED)\b\s*\(?(TEMPORARY|PERMANENT)?\)?\s*#?(\d+)?\s*\**\s*[:-]\**\s*(.*)$",
    re.IGNORECASE,
)
BULLET = re.compile(r"^\s*(?:[-*•]\s+)?")


@dataclass(frozen=True)
class Fact:
    text: str
    previous: str | None = None
    temporary: bool = False
    unused: int = 0  # compactions since a temporary fact was last used
    removed: str | None = None  # the reason, if it was removed

    def __str__(self) -> str:
        label = TEMPORARY_LABEL if self.temporary else ""
        before = f" (before: {self.previous})" if self.previous else ""
        return f"{label}{self.text}{before}"


def same_text(first: str, second: str) -> bool:
    def normalize(text: str) -> str:
        return " ".join(text.lower().split()).rstrip(".")

    return normalize(first) == normalize(second)


def change_lines(changes: str) -> list[str]:
    """The model's change lines, without bullets, blank lines or NONE."""
    lines = (BULLET.sub("", line).strip() for line in changes.splitlines())
    return [line for line in lines if line and line.upper().rstrip(".") != "NONE"]


def change_facts(facts: list[Fact], changes: str) -> tuple[list[Fact], set[int], list[str]]:
    """Apply the model's changes without expiring anything. Also returns the indexes of the facts used.

    Removed facts stay in the list with a reason, so the numbers never shift and nothing is lost.
    """
    updated = list(facts)
    used: set[int] = set()
    log: list[str] = []

    def is_active(index: int) -> bool:
        return 0 <= index < len(facts) and updated[index].removed is None

    def add(text: str, temporary: bool) -> None:
        for index, fact in enumerate(updated):
            if fact.removed is None and same_text(fact.text, text):
                used.add(index)
                return
        updated.append(Fact(text, temporary=temporary))
        log.append(f"added{' (temporary)' if temporary else ''}: {text}")

    for line in change_lines(changes):
        match = COMMAND.match(line)
        if not match:
            add(line, temporary=False)
            continue

        command, kind, number, text = match[1].upper(), match[2] or "", match[3], match[4].strip()
        text = text.removeprefix(TEMPORARY_LABEL)
        index = int(number or 0) - 1
        if command == "USED":
            used.update(int(n) - 1 for n in re.findall(r"\d+", f"{number or ''} {text}"))
        elif not text:
            continue
        elif command == "REMOVE":
            if is_active(index):
                updated[index] = replace(updated[index], removed=text)
                log.append(f"removed: {updated[index].text} ({text})")
        elif command == "UPDATE" and is_active(index):
            used.add(index)
            old = facts[index].text
            if not same_text(old, text):
                updated[index] = replace(updated[index], text=text, previous=old)
                log.append(f"updated: {old} -> {text}")
        else:
            add(text, temporary=kind.upper() == "TEMPORARY")
    return updated, used, log


def apply_changes(facts: list[Fact], changes: str) -> tuple[list[Fact], list[str]]:
    """Apply the model's changes to the facts, and expire unused temporary ones. Also returns a log."""
    updated, used, log = change_facts(facts, changes)
    for index in range(len(facts)):
        fact = updated[index]
        if not fact.temporary or fact.removed is not None:
            continue
        unused = 0 if index in used else fact.unused + 1
        updated[index] = replace(fact, unused=unused)
        if unused >= EXPIRE_AFTER_COMPACTIONS:
            reason = f"not used in the last {EXPIRE_AFTER_COMPACTIONS} compactions"
            updated[index] = replace(updated[index], removed=reason)
            log.append(f"removed: {fact.text} ({reason})")
    return updated, log
