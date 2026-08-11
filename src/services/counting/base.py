from collections.abc import Sequence
from typing import Protocol

from src.models.counting import Message, TokenCount


class CountingError(Exception):
    pass


class UnsupportedModel(CountingError):
    """No tokenizer registered. Fatal by design: a plausible wrong count is
    worse than no count."""

    def __init__(self, model: str) -> None:
        super().__init__(f"No tokenizer registered for model {model!r}.")
        self.model = model


class TokenizerUnavailable(CountingError):
    """Registered, but its vocabulary file is missing. Fixed by
    `just fetch-tokenizers`, not by a code change."""


class TokenCounter(Protocol):
    """Counts the tokens a model will actually evaluate.

    Takes messages rather than a string because every family wraps a
    conversation in its own template before tokenizing, and that wrapper is
    billed. Local, deterministic, sync -- no network, clock, or database.
    """

    def count_text(self, text: str) -> int: ...

    def count_messages(self, messages: Sequence[Message]) -> TokenCount: ...
