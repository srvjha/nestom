"""What the user sees while Nestom works: the spinner, the streamed reply and tool calls."""

import sys
import termios
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.live import Live
from rich.padding import Padding
from rich.segment import Segment
from rich.spinner import Spinner
from rich.text import Text

from nestom import views
from nestom.approvals import Approvals, preview, read_current
from nestom.prompt import ask_choice
from nestom.tools import NEEDS_APPROVAL


@contextmanager
def keys_hidden() -> Iterator[None]:
    """Don't echo keys typed while Nestom works, so they can't scramble the live output.

    They still reach the next prompt. Without this, even the ^C that Ctrl+C echoes can push the
    cursor down a line, and the spinner or reply is then erased one line too low.
    """
    if not sys.stdin.isatty():
        yield
        return
    saved = termios.tcgetattr(sys.stdin)
    quiet = termios.tcgetattr(sys.stdin)
    quiet[3] &= ~(termios.ECHO | termios.ECHOCTL)
    termios.tcsetattr(sys.stdin, termios.TCSANOW, quiet)
    try:
        yield
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSANOW, saved)


class Waiting:
    """A spinner with the seconds since it started, like "thinking… 3s (Ctrl+C to stop)"."""

    def __init__(self, label: str, hint: str) -> None:
        self.label = label
        self.hint = hint
        self.start = time.monotonic()
        self.spinner = Spinner("dots", style=views.ACCENT)

    def __rich__(self) -> Spinner:
        seconds = int(time.monotonic() - self.start)
        self.spinner.update(text=Text(f"{self.label}… {seconds}s ({self.hint})", style="dim"))
        return self.spinner


class LastLines:
    """The last lines of a renderable that fit on the screen. A live area taller than the screen
    can't be redrawn, and would leave copies of itself in the scrollback."""

    def __init__(self, renderable: RenderableType) -> None:
        self.renderable = renderable

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lines = console.render_lines(self.renderable, options, pad=False)
        for line in lines[-max(console.height - 2, 1) :]:
            yield from line
            yield Segment.line()


class ReplyStream:
    """Shows a streamed reply as markdown. Finished paragraphs are printed for good, only the rest is live."""

    def __init__(self, console: Console) -> None:
        self.console = console
        self.text = ""
        self.first = True
        self.live = Live(console=console, vertical_overflow="visible", transient=True, refresh_per_second=8)
        self.live.start()

    def add(self, chunk: str) -> None:
        self.text += chunk
        done, rest = views.split_finished(self.text)
        if done:
            finished = views.reply_block(done, self.first)
            self.text, self.first = rest, False  # before printing, so Ctrl+C can't print it twice
            self.console.print(finished, "")
        self.live.update(LastLines(views.reply_block(self.text, self.first)))

    def end(self) -> None:
        """Replace the live part with the whole of it, printed for good."""
        self.live.stop()
        self.console.print(views.reply_block(self.text.rstrip(), self.first))


class UI:
    """Turns the agent's callbacks into output. Only one thing is live at a time: the spinner or the reply."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False, theme=views.THEME)
        self.waiting: Live | None = None
        self.reply: ReplyStream | None = None
        self.busy = False
        self.last = ""  # what this turn showed last: "", "text" or "tool"
        self.helper_call = False
        self.approvals = Approvals(self.ask)

    def show(self, renderable: RenderableType) -> None:
        """Print something for good, after stopping the spinner and the streamed reply."""
        self.settle()
        self.console.print(renderable)

    def block(self, renderable: RenderableType) -> None:
        """Print something with a blank line above it."""
        self.show(Text())
        self.console.print(renderable)

    def settle(self) -> None:
        """Stop whatever is live, so the next output or question can't fight with it."""
        if self.waiting:
            self.waiting.stop()
            self.waiting = None
        if self.reply:
            self.reply.end()
            self.reply = None

    def wait(self, label: str = "thinking", hint: str = "Ctrl+C to stop") -> None:
        self.settle()
        self.waiting = Live(Waiting(label, hint), console=self.console, transient=True, refresh_per_second=10)
        self.waiting.start()

    def start_turn(self) -> None:
        self.busy = True
        self.last = ""
        self.console.print()
        self.wait()

    def end_turn(self, summary: str) -> None:
        self.busy = False
        self.settle()
        if summary:
            self.console.print(Text(f"\n  {summary}", style="dim"))

    def text(self, chunk: str) -> None:
        if self.reply is None:
            if not chunk.strip():
                return
            self.settle()
            if self.last == "tool":
                self.console.print()
            self.reply = ReplyStream(self.console)
            self.last = "text"
            chunk = chunk.lstrip()
        self.reply.add(chunk)

    def tool_call(self, name: str, arguments: str, helper: bool = False) -> None:
        self.settle()
        if self.last == "text":
            self.console.print()
        self.last = "tool"
        self.console.print(views.tool_call_line(name, arguments, helper))
        self.helper_call = helper
        if name == "delegate_task":
            self.wait("sub-agent working")
        elif name not in NEEDS_APPROVAL:
            self.wait("running")

    def helper_tool_call(self, name: str, arguments: str) -> None:
        self.tool_call(name, arguments, helper=True)

    def tool_result(self, name: str, result: str, helper: bool = False) -> None:
        self.show(views.tool_result_line(name, result, helper))
        if self.busy:
            self.wait()

    def helper_tool_result(self, name: str, result: str) -> None:
        self.tool_result(name, result, helper=True)

    def notice(self, text: str) -> None:
        self.show(views.notice_line(text))
        if self.busy:
            self.wait()

    def error(self, text: str) -> None:
        self.end_with(views.error_line(text))

    def stopped(self) -> None:
        self.end_with(views.stopped_line())

    def end_with(self, line: RenderableType) -> None:
        """Show why a turn ended early, apart from what came before it."""
        self.busy = False
        self.settle()
        if self.last:
            self.console.print()
        self.console.print(line)

    def approve(self, name: str, args: dict[str, Any]) -> bool:
        self.settle()
        allowed = self.approvals(name, args)
        if allowed and self.busy:
            self.wait("running")
        return allowed

    def ask(self, name: str, args: dict[str, Any]) -> str:
        """Show what the change will do, then ask yes, no or always."""
        current = read_current(str(args["path"])) if "path" in args else None
        indent = 4 if self.helper_call else 2
        self.console.print(Padding(preview(name, args, current), (0, 0, 0, indent)))
        who = "the sub-agent's " if self.helper_call else ""
        return ask_choice(f"Allow {who}{name}?", indent)
