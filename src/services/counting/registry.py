from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from src.services.counting.base import TokenCounter, UnsupportedModel
from src.services.counting.llama import Llama3Counter
from src.services.counting.openai import OpenAICounter, use_cache_dir

LLAMA_TOKENIZER_FILE = "llama-3.2.tokenizer.json"


@dataclass(frozen=True)
class TokenizerRule:
    """Maps a model-name prefix to the counter that can price it.

    Prefixes, because providers version models in the name and a dated release
    tokenizes like the one before it. `build` is a factory so a process that
    only prices GPT never reads the 17 MB Llama vocabulary.
    """

    prefix: str
    build: Callable[[], TokenCounter]


class CounterRegistry:
    def __init__(self, rules: Iterable[TokenizerRule]) -> None:
        # Longest prefix wins, so gpt-4o (o200k) is not swallowed by gpt-4
        # (cl100k) -- different vocabularies, one name a prefix of the other.
        self._rules = sorted(rules, key=lambda rule: len(rule.prefix), reverse=True)
        self._instances: dict[str, TokenCounter] = {}

    def for_model(self, model: str) -> TokenCounter:
        name = model.strip().lower()
        rule = next((r for r in self._rules if name.startswith(r.prefix)), None)

        if rule is None:
            raise UnsupportedModel(model)

        if rule.prefix not in self._instances:
            self._instances[rule.prefix] = rule.build()

        return self._instances[rule.prefix]

    def supports(self, model: str) -> bool:
        name = model.strip().lower()
        return any(name.startswith(rule.prefix) for rule in self._rules)


def build_registry(
    tokenizer_dir: Path, tiktoken_cache_dir: Path | None = None
) -> CounterRegistry:
    """The models this project can count today.

    Anthropic is absent on purpose: there is no public local tokenizer for
    Claude, and registering a near-enough one would produce authoritative
    looking numbers that are wrong.
    """
    if tiktoken_cache_dir is not None:
        use_cache_dir(tiktoken_cache_dir)

    llama = Path(tokenizer_dir) / LLAMA_TOKENIZER_FILE

    return CounterRegistry(
        [
            TokenizerRule("gpt-4o", lambda: OpenAICounter.for_encoding("o200k_base")),
            TokenizerRule("gpt-4.1", lambda: OpenAICounter.for_encoding("o200k_base")),
            TokenizerRule("gpt-5", lambda: OpenAICounter.for_encoding("o200k_base")),
            TokenizerRule("gpt-4", lambda: OpenAICounter.for_encoding("cl100k_base")),
            TokenizerRule("gpt-3.5", lambda: OpenAICounter.for_encoding("cl100k_base")),
            # 3.1 and 3.2 share one vocabulary and one template.
            TokenizerRule("llama3.1", lambda: Llama3Counter.from_file(llama)),
            TokenizerRule("llama3.2", lambda: Llama3Counter.from_file(llama)),
        ]
    )
