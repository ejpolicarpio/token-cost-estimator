"""The aggregates, run against real SQL.

Reporting is the first place two implementations compute the same answer: the
in-memory one the fast suite trusts, and the SQL one production uses. A bug in
either is invisible from the other side, so the last test here runs identical
data through both and demands identical results.
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from src.models.pricing import Cost, TokenUsage
from src.models.recording import RecordedUsage
from src.models.reporting import Granularity, GroupBy, SpendFilter
from src.repositories.usage import InMemoryUsageRepository, PostgresUsageRepository

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

AUG = datetime(2026, 8, 1, tzinfo=UTC)
SEP = datetime(2026, 9, 1, tzinfo=UTC)
NOON = datetime(2026, 8, 12, 12, 0, tzinfo=UTC)


def record(
    request_id: str,
    total: str,
    caller: str = "acme-corp",
    endpoint: str = "/v1/summarise",
    model: str = "gpt-4o",
    occurred_at: datetime = NOON,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
) -> RecordedUsage:
    return RecordedUsage(
        request_id=request_id,
        endpoint=endpoint,
        caller=caller,
        model=model,
        provider="openai",
        occurred_at=occurred_at,
        status_code=200,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
        currency="USD",
        input_rate=Decimal("2.50"),
        cached_input_rate=Decimal("1.25"),
        output_rate=Decimal("10.00"),
        price_effective_from=AUG.date(),
        cost=Cost(
            currency="USD",
            input_cost=Decimal(total),
            cached_input_cost=Decimal("0"),
            output_cost=Decimal("0"),
        ),
    )


@pytest.fixture
def usage(session_factory) -> PostgresUsageRepository:
    return PostgresUsageRepository(session_factory)


async def store(repository, *records):
    for entry in records:
        await repository.record(entry)


class TestSpendByInSql:
    async def test_empty_window_sums_to_zero_not_null(self, usage):
        rows, total, requests = await usage.spend_by(
            GroupBy.CALLER, AUG, SEP, SpendFilter(), 50
        )

        assert rows == []
        assert total == Decimal("0")
        assert requests == 0

    async def test_groups_and_orders_by_cost(self, usage):
        await store(
            usage,
            record("a", "1", caller="small"),
            record("b", "100", caller="big"),
            record("c", "50", caller="medium"),
        )

        rows, _, _ = await usage.spend_by(GroupBy.CALLER, AUG, SEP, SpendFilter(), 50)

        assert [r.key for r in rows] == ["big", "medium", "small"]

    async def test_totals_ignore_the_limit(self, usage):
        await store(
            usage, *[record(f"r{i}", "10", caller=f"caller-{i}") for i in range(5)]
        )

        rows, total, requests = await usage.spend_by(
            GroupBy.CALLER, AUG, SEP, SpendFilter(), 2
        )

        assert len(rows) == 2
        assert total == Decimal("50")
        assert requests == 5

    async def test_numeric_sums_keep_sub_cent_precision(self, usage):
        await store(usage, *[record(f"r{i}", "0.000065") for i in range(100)])

        _, total, _ = await usage.spend_by(GroupBy.CALLER, AUG, SEP, SpendFilter(), 50)

        assert total == Decimal("0.006500")

    async def test_filters_are_applied(self, usage):
        await store(
            usage,
            record("a", "10", caller="acme-corp"),
            record("b", "99", caller="globex"),
        )

        _, total, _ = await usage.spend_by(
            GroupBy.MODEL, AUG, SEP, SpendFilter(caller="acme-corp"), 50
        )

        assert total == Decimal("10")


class TestTimeSeriesInSql:
    async def test_date_trunc_buckets_by_utc_day(self, usage):
        await store(
            usage,
            record("a", "10", occurred_at=datetime(2026, 8, 12, 9, tzinfo=UTC)),
            record("b", "5", occurred_at=datetime(2026, 8, 12, 23, tzinfo=UTC)),
            record("c", "3", occurred_at=datetime(2026, 8, 13, 1, tzinfo=UTC)),
        )

        buckets = await usage.spend_over_time(Granularity.DAY, AUG, SEP, SpendFilter())

        assert [(b.period_start.day, b.total_cost) for b in buckets] == [
            (12, Decimal("15")),
            (13, Decimal("3")),
        ]

    async def test_a_non_utc_timestamp_lands_in_the_utc_day(self, usage):
        """23:00 UTC is the 12th, whatever the server's timezone thinks."""
        await store(
            usage, record("a", "10", occurred_at=datetime(2026, 8, 12, 23, tzinfo=UTC))
        )

        buckets = await usage.spend_over_time(Granularity.DAY, AUG, SEP, SpendFilter())

        assert buckets[0].period_start.day == 12

    async def test_weeks_start_on_monday_like_the_budget_windows(self, usage):
        # 2026-08-12 is a Wednesday.
        await store(usage, record("a", "10", occurred_at=NOON))

        buckets = await usage.spend_over_time(Granularity.WEEK, AUG, SEP, SpendFilter())

        assert buckets[0].period_start.day == 10


class TestBothRepositoriesAgree:
    """The fast suite is only worth trusting if the two implementations of
    each aggregate return the same thing."""

    @pytest.fixture
    def dataset(self) -> list[RecordedUsage]:
        callers = ["acme-corp", "globex", "initech"]
        endpoints = ["/v1/summarise", "/v1/classify"]

        return [
            record(
                f"r{index}",
                f"0.{index:04d}",
                caller=callers[index % 3],
                endpoint=endpoints[index % 2],
                occurred_at=AUG + timedelta(days=index % 20, hours=index % 24),
                prompt_tokens=index * 7,
                completion_tokens=index * 3,
            )
            for index in range(60)
        ]

    @pytest.mark.parametrize("group_by", list(GroupBy))
    async def test_spend_by_matches(self, usage, dataset, group_by):
        memory = InMemoryUsageRepository()
        await store(usage, *dataset)
        await store(memory, *dataset)

        from_sql = await usage.spend_by(group_by, AUG, SEP, SpendFilter(), 50)
        from_memory = await memory.spend_by(group_by, AUG, SEP, SpendFilter(), 50)

        assert from_sql == from_memory

    @pytest.mark.parametrize("granularity", list(Granularity))
    async def test_spend_over_time_matches(self, usage, dataset, granularity):
        memory = InMemoryUsageRepository()
        await store(usage, *dataset)
        await store(memory, *dataset)

        from_sql = await usage.spend_over_time(granularity, AUG, SEP, SpendFilter())
        from_memory = await memory.spend_over_time(granularity, AUG, SEP, SpendFilter())

        assert from_sql == from_memory

    async def test_filtered_reports_match(self, usage, dataset):
        memory = InMemoryUsageRepository()
        await store(usage, *dataset)
        await store(memory, *dataset)
        filters = SpendFilter(caller="acme-corp", endpoint="/v1/summarise")

        assert await usage.spend_by(
            GroupBy.MODEL, AUG, SEP, filters, 50
        ) == await memory.spend_by(GroupBy.MODEL, AUG, SEP, filters, 50)
