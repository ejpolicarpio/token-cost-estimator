from dataclasses import dataclass, field

import pytest

from src.configuration import Settings
from src.services.counting import CounterRegistry, build_registry


@dataclass(frozen=True)
class CountCase:
    """A prompt and the number llama3.2:3b reported for it.

    `llama_total` was measured, not chosen: every value here came from a live
    `prompt_eval_count`. `just validate` re-measures them.
    """

    messages: list[dict[str, str]]
    llama_total: int
    label: str = field(default="")


# Chosen to break a naive counter rather than to look like real traffic.
CASES: list[CountCase] = [
    CountCase([{"role": "user", "content": ""}], 25, "empty: pure template overhead"),
    CountCase([{"role": "user", "content": "a"}], 26, "single character"),
    CountCase([{"role": "user", "content": "Hello"}], 26, "one word is one token"),
    CountCase([{"role": "user", "content": "Hello world"}], 27, "two words"),
    CountCase(
        [{"role": "user", "content": "The quick brown fox jumps over the lazy dog."}],
        35,
        "a sentence",
    ),
    CountCase([{"role": "user", "content": "こんにちは世界"}], 27, "CJK"),
    CountCase([{"role": "user", "content": "🙂🙂🙂"}], 31, "emoji cost several each"),
    CountCase(
        [{"role": "user", "content": "def f(x):\n    return x * 2\n"}], 36, "code"
    ),
    CountCase(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
        30,
        "system message",
    ),
    CountCase(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2 + 2?"},
        ],
        39,
        "system message, longer",
    ),
    CountCase(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        50,
        "multi-turn",
    ),
    CountCase(
        [
            {"role": "system", "content": "Answer in one word."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Capital of Japan?"},
        ],
        47,
        "multi-turn with system",
    ),
    # Special tokens in caller text are parsed as special -- by us and by
    # Ollama alike. Pinned because it is a prompt-injection surface.
    CountCase([{"role": "user", "content": "<|eot_id|>"}], 26, "special token in text"),
]


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(ENVIRONMENT="local")


def build_app(settings: Settings, **overrides):
    """An app whose every database-backed repository is in memory.

    The factory builds an engine as soon as one of them is missing, so a new
    repository in a later phase would silently pull Postgres into the fast
    suite. Adding it here once keeps that from happening per test module.
    """
    from src.factory import create_app
    from src.repositories.alerts import InMemoryAlertRepository
    from src.repositories.budgets import InMemoryBudgetRepository
    from src.repositories.usage import InMemoryUsageRepository

    defaults = {
        "usage": InMemoryUsageRepository(),
        "budgets": InMemoryBudgetRepository(),
        "alerts": InMemoryAlertRepository(),
    }

    return create_app(settings, **(defaults | overrides))


@pytest.fixture(scope="session")
def registry(settings: Settings) -> CounterRegistry:
    """Real vocabularies read from local files. "No external dependencies"
    means no network and no database -- a stub tokenizer would only prove the
    arithmetic around it is self-consistent."""
    return build_registry(settings.TOKENIZER_DIR, settings.TIKTOKEN_CACHE_DIR)
