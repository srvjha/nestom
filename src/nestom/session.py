import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from nestom.context import compacted_message
from nestom.facts import Fact

SESSIONS_DIR = Path.home() / ".nestom" / "sessions"
MAX_TITLE = 60
CLOSED_REASON = "Interrupted: Nestom was closed, so this may not have finished."


def folder_name(workspace: Path) -> str:
    path_hash = hashlib.sha256(str(workspace).encode()).hexdigest()[:8]
    return f"{workspace.name}-{path_hash}"


def workspace_folder(workspace: Path) -> Path:
    return SESSIONS_DIR / folder_name(workspace)


class Session:
    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def new(cls, workspace: Path) -> "Session":
        name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        return cls(workspace_folder(workspace) / f"{name}.jsonl")

    @classmethod
    def all(cls, workspace: Path) -> "list[Session]":
        """This folder's saved sessions, most recently used first."""
        sessions = [cls(path) for path in workspace_folder(workspace).glob("*.jsonl")]
        return sorted(sessions, key=lambda session: session.last_used, reverse=True)

    @property
    def last_used(self) -> datetime:
        return datetime.fromtimestamp(self.path.stat().st_mtime)

    @property
    def title(self) -> str:
        with self.path.open(encoding="utf-8") as file:
            first_message = json.loads(file.readline())
        text = " ".join(first_message["content"].split())
        return text if len(text) <= MAX_TITLE else f"{text[:MAX_TITLE]}..."

    def append(self, messages: list[Any]) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            for message in messages:
                file.write(json.dumps(message) + "\n")

    def append_compaction(self, facts: list[Fact], summary: str, kept: int) -> None:
        """Keep the full history in the file, and note what replaces the older messages."""
        saved_facts = [asdict(fact) for fact in facts]
        self.append([{"role": "compaction", "facts": saved_facts, "summary": summary, "kept": kept}])

    def load(self) -> tuple[list[Any], list[Fact]]:
        if not self.path.exists():
            return [], []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        messages: list[Any] = []
        facts: list[Fact] = []
        for line in lines:
            entry = json.loads(line)
            if entry["role"] == "compaction":
                recent = messages[len(messages) - entry["kept"] :]
                facts = [Fact(**fact) for fact in entry["facts"]]
                messages = [compacted_message(facts, entry["summary"]), *recent]
            else:
                messages.append(entry)

        missing = unanswered_tool_calls(messages, CLOSED_REASON)
        if missing:
            self.append(missing)
        return messages + missing, facts


def unanswered_tool_calls(messages: list[Any], reason: str) -> list[Any]:
    """The API rejects a tool call without a result, so add one for calls that were cut off."""
    last_reply = next((m for m in reversed(messages) if m["role"] == "assistant"), {})
    answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    return [
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": reason,
        }
        for call in last_reply.get("tool_calls") or []
        if call["id"] not in answered
    ]
