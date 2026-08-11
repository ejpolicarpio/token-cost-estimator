import pytest
from fastapi.testclient import TestClient

from src.configuration import Settings
from src.factory import create_app
from src.services.counting import CounterRegistry, TokenizerRule
from src.services.counting.llama import Llama3Counter


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings), raise_server_exceptions=False)


def test_counts_a_prompt(client):
    response = client.post(
        "/count",
        json={
            "model": "llama3.2:3b",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "model": "llama3.2:3b",
        "count": {"content_tokens": 1, "overhead_tokens": 25, "total": 26},
    }


def test_unknown_model_is_422(client):
    response = client.post(
        "/count",
        json={
            "model": "claude-opus-4",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )

    assert response.status_code == 422
    assert response.json()["model"] == "claude-opus-4"


def test_empty_conversation_is_rejected(client):
    response = client.post("/count", json={"model": "llama3.2:3b", "messages": []})

    assert response.status_code == 422


def test_missing_vocabulary_is_503(settings, tmp_path):
    """A deployment that never ran `just fetch-tokenizers` should say so rather
    than 500."""
    registry = CounterRegistry(
        [
            TokenizerRule(
                "llama3.2", lambda: Llama3Counter.from_file(tmp_path / "x.json")
            )
        ]
    )
    client = TestClient(
        create_app(settings, counters=registry), raise_server_exceptions=False
    )

    response = client.post(
        "/count",
        json={"model": "llama3.2:3b", "messages": [{"role": "user", "content": "Hi"}]},
    )

    assert response.status_code == 503
    assert "fetch-tokenizers" in response.json()["error"]


def test_health_still_works(client):
    assert client.get("/health").json() == {"status": "ok"}
