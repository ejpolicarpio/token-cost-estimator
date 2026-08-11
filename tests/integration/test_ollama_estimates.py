"""Check an estimate against a real generation.

Phase 1 proved the prompt count. This proves the two claims an estimate makes
about a request that has not run yet:

1. the prompt half is exact -- it matches what the model evaluated;
2. the ceiling holds -- the completion never exceeds max_tokens.

The second is the only guarantee this project offers about completion cost,
so it is worth checking against a model that is actually generating rather
than against a fixture.
"""

from datetime import date

import httpx
import pytest

from src.configuration import Settings
from src.models.counting import Message
from src.repositories.prices import InMemoryPriceRepository
from src.services.clock import FrozenClock
from src.services.estimation import EstimationService
from src.services.forecasting import NoForecaster

pytestmark = pytest.mark.integration

TODAY = date(2026, 8, 11)
MAX_TOKENS = 64

PROMPTS = [
    "Hi",
    "Name three colours.",
    "Explain what a hash map is.",
    "Summarise the causes of World War I in detail.",
]


@pytest.fixture(scope="module")
def ollama(settings: Settings) -> httpx.Client:
    client = httpx.Client(base_url=settings.OLLAMA_BASE_URL, timeout=180.0)

    try:
        client.get("/api/version").raise_for_status()
    except httpx.HTTPError as exc:
        pytest.skip(f"Ollama not reachable: {exc}")

    return client


@pytest.fixture
def service(registry, settings: Settings) -> EstimationService:
    return EstimationService(
        counters=registry,
        prices=InMemoryPriceRepository.from_directory(settings.PRICE_DIR),
        forecaster=NoForecaster(),
        clock=FrozenClock(TODAY),
    )


def generate(client: httpx.Client, model: str, prompt: str, max_tokens: int) -> dict:
    response = client.post(
        "/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"num_predict": max_tokens},
        },
    )
    response.raise_for_status()

    return response.json()


@pytest.mark.parametrize("prompt", PROMPTS)
async def test_estimated_prompt_matches_what_the_model_evaluated(
    ollama, service, settings, prompt
):
    estimate = await service.estimate(
        settings.OLLAMA_MODEL,
        [Message(role="user", content=prompt)],
        max_tokens=MAX_TOKENS,
    )
    actual = generate(ollama, settings.OLLAMA_MODEL, prompt, MAX_TOKENS)

    assert estimate.prompt.tokens.total == actual["prompt_eval_count"]


@pytest.mark.parametrize("prompt", PROMPTS)
async def test_ceiling_holds(ollama, service, settings, prompt):
    estimate = await service.estimate(
        settings.OLLAMA_MODEL,
        [Message(role="user", content=prompt)],
        max_tokens=MAX_TOKENS,
    )
    actual = generate(ollama, settings.OLLAMA_MODEL, prompt, MAX_TOKENS)

    assert estimate.completion.max_tokens is not None
    assert actual["eval_count"] <= estimate.completion.max_tokens


async def test_completion_length_is_not_predictable(ollama, settings):
    """The measurement the design rests on.

    One prompt, one model, nothing changed between runs. If this ever collapses
    to a single value, a forecast becomes defensible and NoForecaster should be
    revisited.
    """
    lengths = [
        generate(ollama, settings.OLLAMA_MODEL, "Explain what a hash map is.", 512)[
            "eval_count"
        ]
        for _ in range(4)
    ]

    assert len(set(lengths)) > 1, f"expected variation across runs, got {lengths}"
