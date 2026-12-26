from rich.console import Console, Group
from rich.text import Text

ACCENT = "cyan"

console = Console(highlight=False)


def welcome(model: str, folder: str, resuming: str | None = None) -> Group:
    """The header shown at start: name, model, folder and a hint."""
    lines = [
        Text.assemble(("◆ nestom", f"bold {ACCENT}"), "  ", (f"{model} · {folder}", "dim")),
        Text("  /help for commands · Esc then Enter for a new line", style="dim"),
    ]
    if resuming:
        lines.append(Text.assemble("  ", ("Resuming: ", "dim"), resuming))
    return Group(*lines)
