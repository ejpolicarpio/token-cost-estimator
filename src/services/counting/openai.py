import os
from collections.abc import Sequence
from pathlib import Path

import tiktoken

from src.models.counting import Message, TokenCount


def use_cache_dir(path: Path) -> None:
    """Point tiktoken at a cache directory we control.

    tiktoken downloads its vocabulary on first use and reads the cache location
    only from the environment. Unset, it caches under the system temp dir, so
    clearing /tmp turns the next offline run into a network call.
    """
    path.mkdir(parents=True, exist_ok=True)
    # setdefault: a real env var is someone stating a preference.
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(path))


class OpenAICounter:
    """Counts OpenAI chat prompts with tiktoken.

    The vocabulary is exact. The envelope is not: OpenAI publishes an
    accounting rule rather than a literal template, and this implements it.

        total = 3 + sum(3 + tokens(role) + tokens(content) per message)

    Unlike the Llama path this cannot be verified locally -- it needs a paid
    call to compare against a real `usage.prompt_tokens`. Tool and
    function-call payloads are not modelled and add tokens this misses.
    """

    TOKENS_PER_MESSAGE = 3
    TOKENS_PER_REPLY = 3

    def __init__(self, encoding: tiktoken.Encoding) -> None:
        self._encoding = encoding

    @classmethod
    def for_encoding(cls, name: str) -> OpenAICounter:
        return cls(tiktoken.get_encoding(name))

    def count_text(self, text: str) -> int:
        # Without disallowed_special=(), a caller writing "<|endoftext|>"
        # raises instead of being counted as ordinary text.
        return len(self._encoding.encode(text, disallowed_special=()))

    def count_messages(self, messages: Sequence[Message]) -> TokenCount:
        content = sum(self.count_text(message.content) for message in messages)

        overhead = self.TOKENS_PER_REPLY + sum(
            self.TOKENS_PER_MESSAGE + self.count_text(message.role.value)
            for message in messages
        )

        return TokenCount(content_tokens=content, overhead_tokens=overhead)
