"""What Nestom shows before it changes something, and the yes, no or always choice."""

import difflib
from collections.abc import Callable
from typing import Any

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from nestom import tools

MAX_DIFF_LINES = 40
MAX_PREVIEW_LINES = 12

Ask = Callable[[str, dict[str, Any]], str]


class Approvals:
    """Asks before each change, except for tools the user chose to always allow in this run."""

    def __init__(self, ask: Ask) -> None:
        self.ask = ask
        self.always: set[str] = set()

    def __call__(self, name: str, args: dict[str, Any]) -> bool:
        if name in self.always:
            return True
        choice = self.ask(name, args)
        if choice == "a":
            self.always.add(name)
        return choice in ("y", "a")


def read_current(path: str) -> str | None:
    """The file's text now, or None if it doesn't exist or can't be read."""
    try:
        return tools.resolve_path(path).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def line_count(text: str) -> str:
    count = len(text.splitlines())
    return "1 line" if count == 1 else f"{count:,} lines"


def more_lines(hidden: int) -> Text:
    return Text(f"… {hidden} more {'line' if hidden == 1 else 'lines'}", style="dim")


def diff_lines(before: str, after: str) -> list[str]:
    """A unified diff without the file name header."""
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
    return [line for line in diff if not line.startswith(("---", "+++"))]


def diff_view(lines: list[str]) -> Text:
    """The diff coloured: added lines green, removed lines red, positions dim."""
    styles = {"+": "green", "-": "red", "@": "dim"}
    text = Text()
    for line in lines[:MAX_DIFF_LINES]:
        text.append(line + "\n", style=styles.get(line[:1], ""))
    if len(lines) > MAX_DIFF_LINES:
        text.append_text(more_lines(len(lines) - MAX_DIFF_LINES))
    text.rstrip()
    return text


def code_preview(path: str, content: str) -> RenderableType:
    """The first lines of a file, highlighted for its type."""
    lines = content.splitlines()
    shown = "\n".join(lines[:MAX_PREVIEW_LINES])
    lexer = Syntax.guess_lexer(path, shown)
    code = Syntax(shown or " ", lexer, theme="ansi_dark", line_numbers=True, word_wrap=True)
    if len(lines) > MAX_PREVIEW_LINES:
        return Group(code, more_lines(len(lines) - MAX_PREVIEW_LINES))
    return code


def box(body: RenderableType, title: str, subtitle: str = "") -> Panel:
    return Panel(
        body,
        title=Text(title, style="bold"),
        title_align="left",
        subtitle=Text(subtitle, style="dim") if subtitle else None,
        subtitle_align="left",
        border_style="dim",
        padding=(0, 1),
    )


def edit_preview(path: str, current: str | None, old_text: str, new_text: str) -> Panel:
    """The edit as a diff. Inside the file when old_text matches once, so the line numbers are real."""
    if current is not None and current.count(old_text) == 1 and old_text:
        lines = diff_lines(current, current.replace(old_text, new_text))
    else:
        lines = diff_lines(old_text, new_text)
    return box(diff_view(lines), path)


def write_preview(path: str, current: str | None, content: str) -> Panel:
    if current is None:
        return new_file_preview(path, content)
    lines = diff_lines(current, content)
    return box(diff_view(lines) if lines else Text("no changes", style="dim"), path, "replaces the whole file")


def new_file_preview(path: str, content: str) -> Panel:
    return box(code_preview(path, content), path, f"new file, {line_count(content)}")


def delete_preview(path: str, current: str | None) -> Text:
    size = f" ({line_count(current)})" if current is not None else ""
    return Text.assemble("Deletes ", (path, "bold"), (size, "dim"))


def command_preview(command: str) -> Panel:
    return box(Syntax(command, "bash", theme="ansi_dark", word_wrap=True), "command")


def preview(name: str, args: dict[str, Any], current: str | None) -> RenderableType:
    """What a change will do. current is the file's text now, or None."""
    path = str(args.get("path", ""))
    match name:
        case "edit_file":
            return edit_preview(path, current, str(args.get("old_text", "")), str(args.get("new_text", "")))
        case "write_file":
            return write_preview(path, current, str(args.get("content", "")))
        case "create_file":
            return new_file_preview(path, str(args.get("content", "")))
        case "delete_file":
            return delete_preview(path, current)
        case "run_command":
            return command_preview(str(args.get("command", "")))
    return Text(str(args))
