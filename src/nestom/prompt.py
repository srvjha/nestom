from collections.abc import Callable, Iterable
from pathlib import Path

from prompt_toolkit import PromptSession, prompt
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.styles import Style


HISTORY_FILE = Path.home() / ".nestom" / "history"

COMMANDS = {
    "/help": "commands and keys",
    "/tokens": "where the tokens went",
    "/facts": "pinned facts from compacting",
    "/compact": "shorten the chat now",
    "/memory": "what it remembers from earlier chats",
    "/remember": "save to memory now",
    "/exit": "quit, or type exit",
}

STYLE = Style.from_dict(
    {
        "marker": "ansicyan bold",
        "key": "ansicyan bold",
        "dim": "ansibrightblack",
        "bottom-toolbar": "noreverse ansibrightblack",
        "completion-menu": "bg:default",
        "completion-menu.completion": "bg:default",
        "completion-menu.completion.current": "bg:default ansicyan bold",
        "completion-menu.meta.completion": "bg:default ansibrightblack",
        "completion-menu.meta.completion.current": "bg:default ansibrightblack",
    }
)


def suggestions(text: str) -> list[tuple[str, str]]:
    """The commands, with their descriptions, that start with what's typed so far."""
    if not text.startswith("/") or " " in text:
        return []
    return [(command, about) for command, about in COMMANDS.items() if command.startswith(text)]


class CommandCompleter(Completer):
    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterable[Completion]:
        text = document.text_before_cursor
        for command, about in suggestions(text):
            yield Completion(command, start_position=-len(text), display_meta=about)


def new_line_keys() -> KeyBindings:
    """Esc then Enter adds a new line, so Enter can send. It works in every terminal."""
    keys = KeyBindings()

    @keys.add("escape", "enter")
    def _new_line(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    return keys


CHOICES = {"y": "yes", "n": "no", "a": "always"}


def choice_keys() -> KeyBindings:
    """y, n or a answers right away, and Enter means no. Other keys do nothing."""
    keys = KeyBindings()

    @keys.add(Keys.Any)
    def _ignore(event: KeyPressEvent) -> None:
        pass

    def choose(choice: str) -> Callable[[KeyPressEvent], None]:
        def handler(event: KeyPressEvent) -> None:
            event.current_buffer.insert_text(CHOICES[choice])
            event.app.exit(result=choice)

        return handler

    for key in CHOICES:
        keys.add(key)(choose(key))
        keys.add(key.upper())(choose(key))
    keys.add("enter")(choose("n"))
    return keys


def ask_choice(question: str, indent: int = 2) -> str:
    """Ask a yes, no or always question: "y", "n" or "a". Ctrl+C raises KeyboardInterrupt, Ctrl+D means no."""
    message = FormattedText(
        [
            ("", " " * indent),
            ("bold", question),
            ("", "  "),
            ("class:key", "y"),
            ("class:dim", " yes · "),
            ("class:key", "n"),
            ("class:dim", " no · "),
            ("class:key", "a"),
            ("class:dim", " always, for this run  "),
        ]
    )
    try:
        return prompt(message, key_bindings=choice_keys(), style=STYLE, reserve_space_for_menu=0)
    except EOFError:
        return "n"


class Prompt:
    """Reads one message at a time. Ctrl+C raises KeyboardInterrupt and Ctrl+D raises EOFError."""

    def __init__(self, toolbar: Callable[[], str]) -> None:
        HISTORY_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.session: PromptSession[str] = PromptSession(
            history=FileHistory(str(HISTORY_FILE)),
            completer=CommandCompleter(),
            complete_while_typing=True,
            key_bindings=new_line_keys(),
            bottom_toolbar=toolbar,
            prompt_continuation="  ",
            style=STYLE,
        )

    def read(self) -> str:
        return self.session.prompt([("class:marker", "› ")])
