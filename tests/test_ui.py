from openai.types import CompletionUsage
from openai.types.completion_usage import PromptTokensDetails
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from nestom.prompt import CommandCompleter, short, suggestions, toolbar_text
from nestom.tokens import TokenCounter


def test_slash_shows_every_command() -> None:
    commands = [command for command, _ in suggestions("/")]
    assert commands == ["/help", "/tokens", "/facts", "/compact", "/memory", "/remember", "/exit"]


def test_suggestions_narrow_as_you_type() -> None:
    assert suggestions("/me") == [("/memory", "what it remembers from earlier chats")]
    assert [command for command, _ in suggestions("/re")] == ["/remember"]
    assert suggestions("/nope") == []


def test_normal_messages_get_no_suggestions() -> None:
    assert suggestions("") == []
    assert suggestions("explain this") == []
    assert suggestions("/tokens please") == []


def test_completer_replaces_what_was_typed() -> None:
    completions = list(CommandCompleter().get_completions(Document("/to"), CompleteEvent()))
    assert [(c.text, c.start_position, c.display_meta_text) for c in completions] == [
        ("/tokens", -3, "where the tokens went")
    ]


def test_short_token_counts() -> None:
    assert [short(n) for n in (850, 1500, 12_345, 250_000)] == ["850", "1.5K", "12K", "250K"]


def test_toolbar_before_any_call() -> None:
    assert toolbar_text("qwen", "app", 900, TokenCounter()) == "qwen · app · context ~900/250K (0%) · $0.000000"


def test_toolbar_after_calls() -> None:
    tokens = TokenCounter()
    for _ in range(2):
        usage = CompletionUsage(
            prompt_tokens=10_000,
            completion_tokens=100,
            total_tokens=10_100,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=7_500),
        )
        usage.cost = 0.01  # type: ignore[attr-defined]
        tokens.add(usage, [], [])
    assert toolbar_text("qwen", "app", 50_000, tokens) == "qwen · app · context ~50K/250K (20%) · 75% cached · $0.0200"
