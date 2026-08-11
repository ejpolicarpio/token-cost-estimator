"""The test that decides whether phase 1 works.

Everything else checks that our arithmetic is self-consistent. This checks it
against a number we did not compute: `prompt_eval_count`, reported by the model
after it evaluated the prompt.
"""

import httpx
import pytest

from src.configuration import Settings
from src.models.counting import Message
from tests.conftest import CASES

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def ollama(settings: Settings) -> httpx.Client:
    client = httpx.Client(base_url=settings.OLLAMA_BASE_URL, timeout=120.0)

    try:
        client.get("/api/version").raise_for_status()
    except httpx.HTTPError as exc:
        pytest.skip(f"Ollama not reachable at {settings.OLLAMA_BASE_URL}: {exc}")

    return client


def prompt_eval_count(
    client: httpx.Client, model: str, messages: list[dict[str, str]]
) -> int:
    # num_predict=1: we want the prompt side, not a generated answer.
    response = client.post(
        "/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": 1},
        },
    )
    response.raise_for_status()

    return int(response.json()["prompt_eval_count"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.label)
def test_local_count_matches_the_model(ollama, registry, settings, case):
    counter = registry.for_model(settings.OLLAMA_MODEL)

    local = counter.count_messages(
        [Message.model_validate(m) for m in case.messages]
    ).total
    actual = prompt_eval_count(ollama, settings.OLLAMA_MODEL, case.messages)

    assert local == actual, (
        f"counted {local}, model evaluated {actual}. Rendered prompt:\n"
        f"{counter.render([Message.model_validate(m) for m in case.messages])!r}"
    )


def test_golden_numbers_have_not_drifted(ollama, settings):
    """The frozen totals in conftest should still be what the model reports.

    Guards against a model or Ollama upgrade quietly changing the template
    underneath the fast suite, which would otherwise keep passing forever.
    """
    for case in CASES:
        actual = prompt_eval_count(ollama, settings.OLLAMA_MODEL, case.messages)
        assert actual == case.llama_total, (
            f"{case.label}: frozen {case.llama_total}, model now reports {actual}"
        )
