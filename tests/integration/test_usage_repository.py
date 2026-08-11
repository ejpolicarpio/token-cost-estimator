"""What the in-memory repository cannot prove.

The fast suite checks that recording behaves correctly. These check the two
things that only exist in the database: that NUMERIC round-trips a Decimal
without losing precision, and that the unique index really does stop a
concurrent replay from double-counting.
"""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from src.configuration import Settings
from src.models.pricing import Cost, TokenUsage
from src.models.recording import RecordedUsage
from src.repositories.prices import InMemoryPriceRepository
from src.repositories.usage import PostgresUsageRepository
from src.services.recording import RecordingService

# Every test here shares the engine's event loop. The engine holds a
# connection pool bound to the loop it was created on, so a test running on its
# own per-function loop would inherit a pool belonging to a different one.
pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

WHEN = datetime(2026, 8, 11, 12, 0, tzinfo=UTC)


def recorded(request_id: str = "req_1", total: str = "12.50") -> RecordedUsage:
    return RecordedUsage(
        request_id=request_id,
        endpoint="/v1/summarise",
        caller="acme-corp",
        model="gpt-4o",
        provider="openai",
        occurred_at=WHEN,
        status_code=200,
        usage=TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000),
        currency="USD",
        input_rate=Decimal("2.50"),
        cached_input_rate=Decimal("1.25"),
        output_rate=Decimal("10.00"),
        price_effective_from=WHEN.date(),
        cost=Cost(
            currency="USD",
            input_cost=Decimal("2.50"),
            cached_input_cost=Decimal("0"),
            output_cost=Decimal(total) - Decimal("2.50"),
        ),
    )


@pytest.fixture
def repository(session_factory) -> PostgresUsageRepository:
    return PostgresUsageRepository(session_factory)


async def test_round_trips_a_record(repository):
    stored, created = await repository.record(recorded())

    assert created is True
    read_back = await repository.get("req_1")
    assert read_back is not None
    assert read_back.caller == "acme-corp"
    assert read_back.cost.total == Decimal("12.50")


async def test_numeric_preserves_sub_cent_precision(repository):
    """The whole point of NUMERIC over float. 26 tokens of gpt-4o is
    $0.000065, and a float column would not give it back unchanged."""
    tiny = recorded("req_tiny")
    tiny.cost.input_cost = Decimal("0.000065")
    tiny.cost.cached_input_cost = Decimal("0")
    tiny.cost.output_cost = Decimal("0")

    await repository.record(tiny)
    read_back = await repository.get("req_tiny")

    assert read_back is not None
    assert read_back.cost.input_cost == Decimal("0.000065")
    assert read_back.cost.total == Decimal("0.000065")


async def test_rates_round_trip_exactly(repository):
    await repository.record(recorded("req_rates"))
    read_back = await repository.get("req_rates")

    assert read_back is not None
    assert read_back.input_rate == Decimal("2.50")
    assert read_back.cached_input_rate == Decimal("1.25")


async def test_a_null_cached_rate_stays_null(repository):
    """None means the provider offers no cached rate. Zero would mean cached
    tokens are free, which is a different and wrong claim."""
    no_cache = recorded("req_nocache")
    no_cache.cached_input_rate = None

    await repository.record(no_cache)
    read_back = await repository.get("req_nocache")

    assert read_back is not None
    assert read_back.cached_input_rate is None


async def test_replay_is_idempotent_at_the_database(repository):
    first, created_first = await repository.record(recorded("req_dup"))
    second, created_second = await repository.record(recorded("req_dup", total="99.00"))

    assert created_first is True
    assert created_second is False
    # The stored row wins: a retry does not rewrite history.
    assert second.cost.total == Decimal("12.50")


async def test_unknown_request_id_returns_none(repository):
    assert await repository.get("never-stored") is None


async def test_service_records_through_postgres(session_factory, settings: Settings):
    """The whole path: price the event, store it, read it back."""
    from src.models.recording import UsageEvent

    service = RecordingService(
        prices=InMemoryPriceRepository.from_directory(settings.PRICE_DIR),
        usage=PostgresUsageRepository(session_factory),
    )

    stored, created = await service.record(
        UsageEvent(
            request_id="req_service",
            endpoint="/v1/summarise",
            caller="globex",
            model="gpt-4o",
            usage=TokenUsage(prompt_tokens=26, completion_tokens=0),
            occurred_at=WHEN,
        )
    )

    assert created is True
    read_back = await service.get("req_service")
    assert read_back is not None
    assert read_back.cost.total == Decimal("0.000065")
    assert read_back.caller == "globex"
