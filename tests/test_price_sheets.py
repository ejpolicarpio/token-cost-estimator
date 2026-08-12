from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from src.configuration import Settings
from src.factory import create_app
from src.repositories.prices import InMemoryPriceRepository
from src.services.clock import FrozenClock

TODAY = date(2026, 8, 11)


@pytest.fixture(scope="module")
def prices(settings: Settings) -> InMemoryPriceRepository:
    return InMemoryPriceRepository.from_directory(settings.PRICE_DIR)


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(
        create_app(settings, clock=FrozenClock(TODAY)), raise_server_exceptions=False
    )


class TestShippedSheets:
    async def test_dated_snapshots_are_priced_apart_from_their_base_model(self, prices):
        """The reason price lookup is exact-match while tokenizer lookup is
        prefix-based: these two share a vocabulary and not a price."""
        base = await prices.price_for("gpt-4o", TODAY)
        snapshot = await prices.price_for("gpt-4o-2024-05-13", TODAY)

        assert base.input == Decimal("2.50")
        assert snapshot.input == Decimal("5.00")

    async def test_no_prefix_fallback_for_an_unrecorded_snapshot(self, prices):
        from src.services.pricing import UnknownModelPrice

        with pytest.raises(UnknownModelPrice):
            await prices.price_for("gpt-4o-2099-01-01", TODAY)

    async def test_models_without_a_cached_rate_load_as_none(self, prices):
        assert (await prices.price_for("gpt-5-pro", TODAY)).cached_input is None
        assert (await prices.price_for("gpt-5", TODAY)).cached_input == Decimal("0.125")

    async def test_local_models_are_free_not_missing(self, prices):
        local = await prices.price_for("llama3.2:3b", TODAY)

        assert local.input == Decimal("0")
        assert local.output == Decimal("0")
        assert local.provider == "local"

    async def test_every_price_carries_its_source(self, prices):
        openai = await prices.price_for("gpt-4o", TODAY)

        assert openai.source.startswith("https://")
        assert openai.currency == "USD"

    async def test_prices_are_decimals_not_floats(self, prices):
        assert isinstance((await prices.price_for("gpt-4o", TODAY)).input, Decimal)

    def test_sheets_actually_loaded(self, prices):
        models = prices.models()

        assert "gpt-4o" in models
        assert "llama3.2:3b" in models
        assert len(models) > 30


class TestPriceEndpoint:
    def test_prices_a_usage(self, client):
        response = client.post(
            "/price",
            json={
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
            },
        )

        assert response.status_code == 200
        body = response.json()
        # Raw cost is normalised ("12.5"); total_display is quantized, so its
        # trailing zero is deliberate.
        assert Decimal(body["cost"]["total"]) == Decimal("12.50")
        assert body["total_display"] == "12.50"
        assert body["as_of"] == "2026-08-11"

    def test_small_request_keeps_full_precision_alongside_display(self, client):
        response = client.post(
            "/price",
            json={
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 26, "completion_tokens": 0},
            },
        )

        body = response.json()
        assert body["cost"]["total"] == "0.000065"
        assert body["total_display"] == "0.00"

    def test_a_paid_model_with_real_usage_is_not_free(self, client):
        """Zero usage costs zero on every model. That is correct, but it makes
        an all-zero request look like pricing is broken, so pin a real one."""
        response = client.post(
            "/price",
            json={
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 50_000, "completion_tokens": 50_000},
            },
        )

        body = response.json()
        # Compared as Decimal, not string: the serialised scale follows the
        # operands ("0.50", not "0.500") and is cosmetic.
        assert Decimal(body["cost"]["input_cost"]) == Decimal("0.125")
        assert Decimal(body["cost"]["output_cost"]) == Decimal("0.50")
        assert Decimal(body["cost"]["total"]) == Decimal("0.625")
        # total_display is quantized, so its scale is fixed.
        assert body["total_display"] == "0.63"

    def test_zero_usage_costs_zero_on_a_paid_model(self, client):
        body = client.post(
            "/price",
            json={
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            },
        ).json()

        assert Decimal(body["cost"]["total"]) == Decimal("0")

    def test_documented_examples_are_not_zero(self, client):
        """Swagger pre-fills from these; zeros there make the API look broken."""
        schema = client.get("/openapi.json").json()
        usage = schema["components"]["schemas"]["TokenUsage"]["properties"]

        assert usage["prompt_tokens"]["examples"] == [50000]
        assert usage["completion_tokens"]["examples"] == [50000]

    def test_local_model_is_free(self, client):
        response = client.post(
            "/price",
            json={
                "model": "llama3.2:3b",
                "usage": {"prompt_tokens": 5000, "completion_tokens": 5000},
            },
        )

        assert response.status_code == 200
        assert Decimal(response.json()["cost"]["total"]) == Decimal("0")

    def test_unpriced_model_is_422_not_free(self, client):
        response = client.post(
            "/price",
            json={
                "model": "totally-made-up",
                "usage": {"prompt_tokens": 100, "completion_tokens": 100},
            },
        )

        assert response.status_code == 422
        assert response.json()["model"] == "totally-made-up"

    def test_asking_before_any_recorded_price_is_422(self, client):
        response = client.post(
            "/price",
            json={
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 100, "completion_tokens": 100},
                "as_of": "2020-01-01",
            },
        )

        assert response.status_code == 422
        assert "earliest recorded" in response.json()["error"]

    def test_cached_tokens_on_a_model_without_a_cached_rate_is_422(self, client):
        response = client.post(
            "/price",
            json={
                "model": "gpt-5-pro",
                "usage": {
                    "prompt_tokens": 100,
                    "cached_prompt_tokens": 50,
                    "completion_tokens": 0,
                },
            },
        )

        assert response.status_code == 422
        assert "cached input rate" in response.json()["error"]

    def test_response_reports_which_price_version_was_used(self, client):
        body = client.post(
            "/price",
            json={
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 100, "completion_tokens": 0},
            },
        ).json()

        assert body["effective_from"] == "2026-08-11"
        assert body["source"].startswith("https://")
