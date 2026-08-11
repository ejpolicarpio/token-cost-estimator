from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from src.configuration import Settings
from src.factory import create_app
from src.models.counting import Message, TokenCount
from src.models.estimation import Forecast, ForecastBasis
from src.models.pricing import ModelPrice
from src.services.clock import FrozenClock
from src.services.estimation import EstimationService, estimate
from src.services.forecasting import FixedForecaster, NoForecaster

TODAY = date(2026, 8, 11)


def price(input: str = "2.50", output: str = "10.00") -> ModelPrice:
    return ModelPrice(
        model="gpt-4o",
        provider="openai",
        currency="USD",
        effective_from=date(2026, 1, 1),
        input=Decimal(input),
        output=Decimal(output),
        cached_input=Decimal("1.25"),
    )


def count(content: int = 100, overhead: int = 25) -> TokenCount:
    return TokenCount(content_tokens=content, overhead_tokens=overhead)


class TestPromptHalfIsExact:
    def test_prompt_cost_uses_total_tokens_not_content(self):
        """Phase 1's finding carried forward: providers bill the rendered
        prompt, so the template overhead is priced too."""
        result = estimate(count(content=100, overhead=25), price(), TODAY)

        # 125 tokens at $2.50/1M, not 100.
        assert result.prompt.cost == Decimal("0.0003125")

    def test_prompt_cost_is_exact_not_rounded(self):
        result = estimate(count(content=1, overhead=25), price(), TODAY)

        assert result.prompt.cost == Decimal("0.000065")

    def test_floor_is_the_prompt_cost(self):
        """What you pay even if the model returns nothing at all."""
        result = estimate(count(), price(), TODAY)

        assert result.floor_total == result.prompt.cost


class TestCompletionHalfIsNotExact:
    def test_without_max_tokens_there_is_no_ceiling(self):
        """An honest None. The provider applies its own default cap, which we
        do not know, so nothing here can be called an upper bound."""
        result = estimate(count(), price(), TODAY)

        assert result.completion.max_cost is None
        assert result.max_total is None
        assert result.completion.bounded is False

    def test_max_tokens_gives_a_true_ceiling(self):
        result = estimate(count(), price(), TODAY, max_tokens=1000)

        # 1000 output tokens at $10/1M
        assert result.completion.max_cost == Decimal("0.01")
        assert result.max_total == result.prompt.cost + Decimal("0.01")
        assert result.completion.bounded is True

    def test_without_a_forecast_expected_is_absent_not_zero(self):
        """Zero would be a claim that the model returns nothing. None is the
        truth: we do not know."""
        result = estimate(count(), price(), TODAY)

        assert result.completion.expected_cost is None
        assert result.expected_total is None
        assert result.completion.basis is ForecastBasis.NONE

    def test_forecast_produces_an_expected_cost_and_records_its_basis(self):
        result = estimate(
            count(),
            price(),
            TODAY,
            forecast=Forecast(
                tokens=400, basis=ForecastBasis.HISTORY, detail="p50 over 30d"
            ),
        )

        assert result.completion.expected_cost == Decimal("0.004")
        assert result.completion.basis is ForecastBasis.HISTORY
        assert result.completion.detail == "p50 over 30d"

    def test_expected_and_ceiling_are_reported_side_by_side(self):
        """Neither replaces the other: one is a guess, one is a guarantee."""
        result = estimate(
            count(),
            price(),
            TODAY,
            max_tokens=1000,
            forecast=Forecast(tokens=400, basis=ForecastBasis.HISTORY),
        )

        assert result.expected_total is not None
        assert result.max_total is not None
        assert result.expected_total < result.max_total

    def test_a_forecast_may_exceed_the_ceiling_and_is_not_silently_clamped(self):
        """If a forecast says 5000 and the cap is 100, that disagreement is
        information -- hiding it would hide a mis-set cap."""
        result = estimate(
            count(),
            price(),
            TODAY,
            max_tokens=100,
            forecast=Forecast(tokens=5000, basis=ForecastBasis.HISTORY),
        )

        assert result.expected_total > result.max_total


class TestForecasters:
    async def test_default_forecaster_declines_to_guess(self):
        assert await NoForecaster().forecast("gpt-4o", 100) is None

    async def test_fixed_forecaster_reports_a_value(self):
        forecast = await FixedForecaster(250).forecast("gpt-4o", 100)

        assert forecast is not None
        assert forecast.tokens == 250


class TestEstimationService:
    @pytest.fixture
    def service(self, registry, settings: Settings) -> EstimationService:
        from src.repositories.prices import InMemoryPriceRepository

        return EstimationService(
            counters=registry,
            prices=InMemoryPriceRepository.from_directory(settings.PRICE_DIR),
            forecaster=NoForecaster(),
            clock=FrozenClock(TODAY),
        )

    async def test_counts_prices_and_estimates_end_to_end(self, service):
        result = await service.estimate(
            "gpt-4o", [Message(role="user", content="Hello")], max_tokens=100
        )

        # Phase 1: "Hello" is 1 content token + 7 overhead on gpt-4o.
        assert result.prompt.tokens.total == 8
        assert result.prompt.cost == Decimal("0.00002")
        assert result.max_total is not None

    async def test_caller_hint_outranks_the_forecaster(self, service):
        result = await service.estimate(
            "gpt-4o",
            [Message(role="user", content="Hello")],
            expected_completion_tokens=300,
        )

        assert result.completion.expected_tokens == 300
        assert result.completion.basis is ForecastBasis.CALLER_HINT

    async def test_uses_the_injected_clock(self, service):
        result = await service.estimate("gpt-4o", [Message(role="user", content="Hi")])

        assert result.as_of == TODAY

    async def test_local_model_estimates_to_zero(self, service):
        result = await service.estimate(
            "llama3.2:3b",
            [Message(role="user", content="Explain what a hash map is.")],
            max_tokens=512,
        )

        assert result.prompt.tokens.total == 33
        assert result.max_total == Decimal("0")


class TestEstimateEndpoint:
    @pytest.fixture
    def client(self, settings: Settings) -> TestClient:
        return TestClient(
            create_app(settings, clock=FrozenClock(TODAY)),
            raise_server_exceptions=False,
        )

    def test_estimates_a_prompt(self, client):
        response = client.post(
            "/estimate",
            json={
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "Explain what a hash map is."}
                ],
                "max_tokens": 512,
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["prompt"]["tokens"]["total"] > 0
        assert body["max_total"] is not None
        assert body["expected_total"] is None
        assert body["completion"]["basis"] == "none"

    def test_unbounded_request_says_so(self, client):
        body = client.post(
            "/estimate",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        ).json()

        assert body["completion"]["bounded"] is False
        assert body["max_total"] is None
        assert body["floor_total"] is not None

    def test_unknown_model_is_422(self, client):
        response = client.post(
            "/estimate",
            json={
                "model": "claude-opus-4",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert response.status_code == 422

    def test_unpriced_but_countable_model_is_422(self, client):
        """llama3.1 has a tokenizer but no price sheet entry: countable,
        not priceable."""
        response = client.post(
            "/estimate",
            json={
                "model": "llama3.1:8b",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert response.status_code == 422
        assert "No price" in response.json()["error"]
