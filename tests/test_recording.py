from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from src.configuration import Settings
from src.factory import create_app
from src.models.pricing import TokenUsage
from src.models.recording import UsageEvent
from src.repositories.budgets import InMemoryBudgetRepository
from src.repositories.prices import InMemoryPriceRepository
from src.repositories.usage import InMemoryUsageRepository
from src.services.pricing import UnknownModelPrice
from src.services.recording import RecordingService

WHEN = datetime(2026, 8, 11, 12, 0, tzinfo=UTC)


def event(request_id: str = "req_1", **overrides) -> UsageEvent:
    defaults = {
        "request_id": request_id,
        "endpoint": "/v1/summarise",
        "caller": "acme-corp",
        "model": "gpt-4o",
        "usage": TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000),
        "occurred_at": WHEN,
    }

    return UsageEvent(**(defaults | overrides))


@pytest.fixture
def usage() -> InMemoryUsageRepository:
    return InMemoryUsageRepository()


@pytest.fixture
def service(settings: Settings, usage: InMemoryUsageRepository) -> RecordingService:
    return RecordingService(
        prices=InMemoryPriceRepository.from_directory(settings.PRICE_DIR), usage=usage
    )


class TestRecording:
    async def test_prices_and_stores_a_request(self, service):
        recorded, created = await service.record(event())

        assert created is True
        assert recorded.cost.total == Decimal("12.50")
        assert recorded.provider == "openai"

    async def test_stores_the_rates_that_were_applied(self, service):
        """So the row can be audited without the price sheet, and so an edited
        sheet is detectable rather than silently rewriting history."""
        recorded, _ = await service.record(event())

        assert recorded.input_rate == Decimal("2.50")
        assert recorded.output_rate == Decimal("10.00")
        assert recorded.price_effective_from.isoformat() == "2026-08-11"

    async def test_attribution_is_recorded(self, service):
        recorded, _ = await service.record(
            event(endpoint="/v1/classify", caller="globex")
        )

        assert recorded.endpoint == "/v1/classify"
        assert recorded.caller == "globex"

    async def test_prices_against_when_it_happened_not_now(self, service):
        """A replayed backlog must be priced at the rate that applied then."""
        with pytest.raises(Exception) as exc:
            await service.record(event(occurred_at=datetime(2020, 1, 1, tzinfo=UTC)))

        assert "earliest recorded" in str(exc.value)

    async def test_unpriced_model_is_refused_not_recorded_as_free(self, service, usage):
        with pytest.raises(UnknownModelPrice):
            await service.record(event(model="totally-made-up"))

        assert usage.records == {}

    async def test_failed_requests_are_still_recorded(self, service):
        """An outage is exactly when you want to know who was calling, and a
        failed call can still have burned prompt tokens."""
        recorded, _ = await service.record(
            event(
                status_code=500,
                usage=TokenUsage(prompt_tokens=1_000_000, completion_tokens=0),
            )
        )

        assert recorded.status_code == 500
        assert recorded.cost.total == Decimal("2.50")

    async def test_defaults_occurred_at_to_now(self, service):
        recorded, _ = await service.record(event(occurred_at=None))

        assert recorded.occurred_at.tzinfo is not None


class TestIdempotency:
    async def test_replaying_the_same_request_id_does_not_double_count(
        self, service, usage
    ):
        first, created_first = await service.record(event("req_dup"))
        second, created_second = await service.record(event("req_dup"))

        assert created_first is True
        assert created_second is False
        assert len(usage.records) == 1
        assert first.cost.total == second.cost.total

    async def test_a_replay_returns_the_original_not_the_resubmission(
        self, service, usage
    ):
        """The stored row wins. Otherwise a retry carrying different numbers
        would silently rewrite history."""
        await service.record(
            event(
                "req_dup",
                usage=TokenUsage(prompt_tokens=1_000_000, completion_tokens=0),
            )
        )
        second, _ = await service.record(
            event(
                "req_dup",
                usage=TokenUsage(prompt_tokens=9_000_000, completion_tokens=0),
            )
        )

        assert second.usage.prompt_tokens == 1_000_000

    async def test_different_request_ids_both_count(self, service, usage):
        await service.record(event("req_a"))
        await service.record(event("req_b"))

        assert len(usage.records) == 2


class TestRecordingEndpoint:
    @pytest.fixture
    def client(self, settings: Settings, usage: InMemoryUsageRepository) -> TestClient:
        # Every database-backed repository must be injected: the factory builds
        # an engine as soon as one of them is missing.
        return TestClient(
            create_app(settings, usage=usage, budgets=InMemoryBudgetRepository()),
            raise_server_exceptions=False,
        )

    def body(self, request_id: str = "req_1", **overrides) -> dict:
        payload = {
            "request_id": request_id,
            "endpoint": "/v1/summarise",
            "caller": "acme-corp",
            "model": "gpt-4o",
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
            "occurred_at": WHEN.isoformat(),
        }

        return payload | overrides

    def test_records_and_returns_201(self, client):
        response = client.post("/usage", json=self.body())

        assert response.status_code == 201
        assert response.json()["created"] is True
        assert Decimal(response.json()["recorded"]["cost"]["total"]) == Decimal("12.50")

    def test_a_replay_returns_200_not_201(self, client):
        client.post("/usage", json=self.body("req_x"))
        response = client.post("/usage", json=self.body("req_x"))

        assert response.status_code == 200
        assert response.json()["created"] is False

    def test_reads_back_by_request_id(self, client):
        client.post("/usage", json=self.body("req_read"))
        response = client.get("/usage/req_read")

        assert response.status_code == 200
        assert response.json()["caller"] == "acme-corp"

    def test_unknown_request_id_is_404(self, client):
        assert client.get("/usage/nope").status_code == 404

    def test_unpriced_model_is_422(self, client):
        response = client.post("/usage", json=self.body(model="totally-made-up"))

        assert response.status_code == 422

    def test_the_fast_suite_never_opens_a_database(self, client):
        """An injected usage repository means no engine is built at all."""
        assert client.app.engine is None
