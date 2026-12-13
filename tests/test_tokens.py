from openai.types import CompletionUsage

from nestom.tokens import TokenCounter


def usage(prompt: int, cached: int | None) -> CompletionUsage:
    details = None if cached is None else {"cached_tokens": cached}
    return CompletionUsage.model_validate(
        {"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5, "prompt_tokens_details": details}
    )


def test_counts_cached_tokens_even_when_missing() -> None:
    tokens = TokenCounter()
    tokens.add(usage(1000, None), [{"role": "user", "content": "hi"}], [])
    tokens.add(usage(1200, 900), [{"role": "user", "content": "hi"}], [])
    assert (tokens.input_tokens, tokens.cached_tokens) == (2200, 900)
