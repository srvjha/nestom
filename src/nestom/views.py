"""Pure functions that turn Nestom's data into text and rich renderables. Nothing here prints."""

import json
import re
from typing import ClassVar

from rich import markdown
from rich.console import Console, ConsoleOptions, Group, JustifyMethod, RenderableType, RenderResult
from rich.padding import Padding
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from nestom import tools
from nestom.context import MAX_CONTEXT_TOKENS
from nestom.facts import Fact
from nestom.memory import Memory
from nestom.prompt import COMMANDS
from nestom.tokens import TokenCounter

ACCENT = "cyan"
REPLY_MARK = "◆"
CALL_MARK = "▸"
HELPER_MARK = "↳"
RESULT_MARK = "└"
MAX_ARGUMENT = 200

THEME = Theme(
    {
        "markdown.code": ACCENT,
        "markdown.h1": "bold underline",
        "markdown.h2": "bold",
        "markdown.h3": "bold",
        "markdown.h4": "bold dim",
        "markdown.block_quote": "dim",
        "markdown.item.number": "default",
        "markdown.link": ACCENT,
        "markdown.link_url": "dim underline",
        "markdown.table.border": "dim",
        "markdown.table.header": "bold",
    }
)

KEY_ARGUMENTS = {"run_command": "command", "delegate_task": "task"}
EXIT_CODE = re.compile(r"^\[exit code (-?\d+)\]\n")
TIMED_OUT = re.compile(r"^\[(stopped after \d+ seconds)\]\n")
NOT_A_NEW_BLOCK = re.compile(r"^(\s|[-*+] |\d+[.)] )")


class CodeBlock(markdown.CodeBlock):
    """A code block indented by two spaces, without the blank rows above and below."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield Syntax(str(self.text).rstrip(), self.lexer_name, theme=self.theme, word_wrap=True, padding=(0, 2))


class Heading(markdown.Heading):
    LEVEL_ALIGN: ClassVar[dict[str, JustifyMethod]] = {}  # every heading on the left, none centered


class Markdown(markdown.Markdown):
    elements = {**markdown.Markdown.elements, "fence": CodeBlock, "code_block": CodeBlock, "heading_open": Heading}


def one_line(text: str, limit: int = MAX_ARGUMENT) -> str:
    """The first line of text, cut to limit characters."""
    lines = text.strip().splitlines() or [""]
    line = lines[0]
    if len(line) > limit or len(lines) > 1:
        return line[: limit - 1].rstrip() + "…"
    return line


def key_argument(name: str, arguments: str) -> str:
    """The argument that says what a tool call does: its path, command or task."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return one_line(arguments)
    if not isinstance(args, dict):
        return one_line(arguments)
    value = args.get(KEY_ARGUMENTS.get(name, "path"))
    if value is None:
        return "." if name == "list_files" else one_line(arguments)
    return one_line(str(value))


def count_lines(text: str) -> str:
    count = len(text.splitlines())
    return "1 line" if count == 1 else f"{count:,} lines"


def command_summary(result: str) -> tuple[str, bool]:
    """Like "exit 0 · 14 lines". A failed or timed out command counts as an error."""
    if match := EXIT_CODE.match(result) or TIMED_OUT.match(result):
        output = result[match.end() :]
        lines = "no output" if output == "(no output)" else count_lines(output)
        status = match.group(1)
        if match.re is EXIT_CODE:
            return f"exit {status} · {lines}", status != "0"
        return f"{status} · {lines}", True
    return one_line(result), False


def result_summary(name: str, result: str) -> tuple[str, bool]:
    """A short summary of a tool result, and whether it is an error."""
    if result.startswith("Error: "):
        error = result.removeprefix("Error: ").replace(f"{tools.WORKSPACE}/", "")
        return one_line(error), True
    if result.startswith("The user declined"):
        return "declined, nothing changed", False
    match name:
        case "read_file":
            truncated = " (cut short)" if "\n[truncated: " in result else ""
            return f"read {count_lines(result)}{truncated}", False
        case "list_files":
            count = 0 if result == "(empty)" else len(result.splitlines())
            return ("empty folder" if not count else f"{count} entries"), False
        case "run_command":
            return command_summary(result)
        case "delegate_task":
            return f"sub-agent finished · {count_lines(result)}", False
        case "create_file" | "write_file" | "edit_file" | "delete_file":
            return result.split()[0].lower(), False
    return one_line(result), False


def split_finished(text: str) -> tuple[str, str]:
    """Split a reply that is still streaming into finished paragraphs and the part still being written.

    It cuts only at a blank line outside code blocks, followed by a complete line that starts a new
    block, so a list or code block is never cut in two.
    """
    lines = text.split("\n")
    in_code = False
    cut = position = 0
    for index, line in enumerate(lines[:-2]):
        position += len(line) + 1
        if line.lstrip().startswith("```"):
            in_code = not in_code
        following = lines[index + 1]
        if not in_code and not line.strip() and following.strip() and not NOT_A_NEW_BLOCK.match(following):
            cut = position
    return text[:cut].rstrip(), text[cut:]


def short(count: int) -> str:
    """A token count in a few characters, like 850, 1.5K or 250K."""
    if count < 1000:
        return str(count)
    if count < 10_000:
        return f"{count / 1000:.1f}K"
    return f"{count // 1000}K"


def money(cost: float) -> str:
    return f"${cost:.4f}" if cost >= 0.01 else f"${cost:.6f}"


def toolbar_text(model: str, folder: str, context_tokens: int, tokens: TokenCounter) -> str:
    """The line under the prompt: model, folder, context use, cached share and session cost."""
    used = round(100 * context_tokens / MAX_CONTEXT_TOKENS)
    parts = [model, folder, f"context ~{short(context_tokens)}/{short(MAX_CONTEXT_TOKENS)} ({used}%)"]
    if tokens.input_tokens:
        parts.append(f"{round(100 * tokens.cached_tokens / tokens.input_tokens)}% cached")
    parts.append(money(tokens.cost))
    return " · ".join(parts)


def gutter(mark: Text | str, body: RenderableType, indent: int = 0) -> Table:
    """The body with a one-character mark to its left, so wrapped lines stay aligned."""
    grid = Table.grid(padding=(0, 1))
    if indent:
        grid.add_column(width=indent - 1)
    grid.add_column(width=1, no_wrap=True)
    grid.add_column()
    grid.add_row(*([""] if indent else []), mark, body)
    return grid


def reply_block(text: str, first: bool) -> Table:
    mark = Text(REPLY_MARK, style=ACCENT) if first else ""
    return gutter(mark, Markdown(text, code_theme="ansi_dark"))


def tool_call_line(name: str, arguments: str, helper: bool = False) -> Table:
    mark = Text(HELPER_MARK, style="dim") if helper else Text(CALL_MARK, style=ACCENT)
    line = Text.assemble((name, "bold"), "  ", key_argument(name, arguments), no_wrap=True, overflow="ellipsis")
    return gutter(mark, line, indent=2 if helper else 0)


def tool_result_line(name: str, result: str, helper: bool = False) -> Table:
    summary, failed = result_summary(name, result)
    text = Text(summary, style="red" if failed else "dim", no_wrap=True, overflow="ellipsis")
    return gutter(Text(RESULT_MARK, style="dim"), text, indent=4 if helper else 2)


def notice_line(text: str, style: str = "dim") -> Table:
    lines = "\n".join(line.strip() for line in text.strip().splitlines())
    return gutter(Text("·", style=style), Text(lines, style=style))


def error_line(text: str) -> Table:
    return gutter(Text("✗", style="red"), Text(text, style="red"))


def stopped_line() -> Table:
    return gutter(Text("■"), Text.assemble(("Stopped.", "bold"), (" Ctrl+C again at the prompt quits.", "dim")))


def input_text(total: int, cached: int) -> str:
    return f"in {total:,} ({cached:,} cached)" if cached else f"in {total:,}"


def totals_text(tokens: TokenCounter) -> str:
    return f"{input_text(tokens.input_tokens, tokens.cached_tokens)} · out {tokens.output_tokens:,} · {money(tokens.cost)}"


def turn_summary(before: TokenCounter, after: TokenCounter, seconds: float) -> str:
    """One quiet line after a turn: how long it took and what its model calls used."""
    calls = after.calls - before.calls
    if not calls:
        return ""
    turn = TokenCounter(
        input_tokens=after.input_tokens - before.input_tokens,
        cached_tokens=after.cached_tokens - before.cached_tokens,
        output_tokens=after.output_tokens - before.output_tokens,
        cost=after.cost - before.cost,
    )
    plural = "call" if calls == 1 else "calls"
    return f"{seconds:.0f}s · {calls} {plural} · {totals_text(turn)}"


def welcome(model: str, folder: str, resuming: str | None = None) -> Group:
    """The header shown at start: name, model, folder and a hint."""
    lines = [
        Text.assemble((f"{REPLY_MARK} nestom", f"bold {ACCENT}"), "  ", (f"{model} · {folder}", "dim")),
        Text("  /help for commands · Esc then Enter for a new line", style="dim"),
    ]
    if resuming:
        lines.append(Text.assemble("  ", ("Resuming: ", "dim"), resuming))
    return Group(*lines)


def heading(text: str) -> Text:
    return Text(text, style="bold")


def token_details(tokens: TokenCounter, provider: str) -> RenderableType:
    """The /tokens view: the last call's input and output, and the session totals."""
    if not tokens.calls:
        return notice_line("No model calls yet.")
    table = Table(box=None, show_header=False, padding=(0, 2, 0, 2))
    table.add_column()
    table.add_column(justify="right")
    table.add_row(heading("Last call, input (estimated)"), "")
    for label, count in tokens.last_input.items():
        table.add_row(label, f"~{count:,}")
    table.add_row("", "")
    table.add_row(heading("Last call, output"), "")
    for label, count in tokens.last_output.items():
        table.add_row(label, f"{count:,}")
    calls = "1 model call" if tokens.calls == 1 else f"{tokens.calls} model calls"
    footer = Text.assemble(
        ("  Session  ", "bold"),
        totals_text(tokens),
        (f"\n  {calls}, the last one served by {provider or 'an unknown provider'}", "dim"),
    )
    return Group(table, Text(), footer)


KEYS = {
    "Enter": "send",
    "Esc then Enter": "new line (pasting several lines works too)",
    "Up / Down": "earlier messages",
    "Ctrl+C": "stop the current task; at the prompt, quit",
    "Ctrl+D": "quit",
}
APPROVAL_KEYS = {
    "y": "yes",
    "n or Enter": "no",
    "a": "always allow that tool, until Nestom quits",
}


def help_view() -> Padding:
    """The /help view: the commands and the keys."""
    table = Table.grid(padding=(0, 3))
    table.add_column(no_wrap=True)
    table.add_column()
    sections = {"Commands": COMMANDS, "Keys": KEYS, "Before a change": APPROVAL_KEYS}
    for title, rows in sections.items():
        if title != "Commands":
            table.add_row("", "")
        table.add_row(heading(title), "")
        for left, right in rows.items():
            table.add_row(Text(left, style=ACCENT), right)
    note = Text("\nQuitting saves what to remember for the next chat. Ctrl+C while it saves skips it.", style="dim")
    return Padding(Group(table, note), (0, 0, 0, 2), expand=False)


def numbered_list(title: str, rows: list[tuple[int, str, str]]) -> Padding:
    """A heading and numbered rows of (number, text, note). The note is dim, in brackets."""
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="right", style="dim")
    table.add_column()
    for number, text, note in rows:
        table.add_row(f"{number}.", Text.assemble(text, (f" ({note})" if note else "", "dim")))
    return Padding(Group(heading(title), table), (0, 0, 0, 2), expand=False)


def facts_view(facts: list[Fact]) -> RenderableType:
    if not facts:
        return notice_line("No pinned facts yet. They are created when the chat is compacted.")
    return removable_list(
        "Pinned facts",
        [(fact, "") for fact in facts],
    )


def memories_view(memories: list[Memory]) -> RenderableType:
    if not memories:
        return notice_line("No memories yet. They are saved when a chat ends, or with /remember.")
    return removable_list(
        "Memories from earlier chats in this folder",
        [(m.fact, f"last used {m.used}" if m.fact.temporary else "") for m in memories],
    )


def removable_list(title: str, items: list[tuple[Fact, str]]) -> RenderableType:
    numbered = list(enumerate(items, start=1))
    active = [(n, str(fact), note) for n, (fact, note) in numbered if fact.removed is None]
    removed = [(n, fact.text, fact.removed or "") for n, (fact, _) in numbered if fact.removed]
    parts = [numbered_list(title, active)]
    if removed:
        parts += [Text(), numbered_list("Removed, no longer sent to the model", removed)]
    return Group(*parts)
