from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from src.configuration import Settings
from src.models.pricing import Cost, TokenUsage
from src.models.recording import RecordedUsage
from src.models.reporting import Granularity, GroupBy, SpendFilter
from src.repositories.usage import InMemoryUsageRepository
from src.services.reporting import ReportingService
from tests.conftest import build_app

AUG = datetime(2026, 8, 1, tzinfo=UTC)
SEP = datetime(2026, 9, 1, tzinfo=UTC)


def record(
    request_id: str,
    total: str,
    caller: str = "acme-corp",
    endpoint: str = "/v1/summarise",
    model: str = "gpt-4o",
    occurred_at: datetime = datetime(2026, 8, 12, 12, 0, tzinfo=UTC),
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
) -> RecordedUsage:
    return RecordedUsage(
        request_id=request_id,
        endpoint=endpoint,
        caller=caller,
        model=model,
        provider="openai" if model.startswith("gpt") else "local",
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
def usage() -> InMemoryUsageRepository:
    return InMemoryUsageRepository()


@pytest.fixture
def reports(usage: InMemoryUsageRepository) -> ReportingService:
    return ReportingService(usage=usage)


async def populate(usage: InMemoryUsageRepository, *records: RecordedUsage) -> None:
    for entry in records:
        await usage.record(entry)


class TestSpendBy:
    async def test_empty_window_reports_zero_not_null(self, reports):
        report = await reports.spend_by(GroupBy.CALLER, AUG, SEP)

        assert report.rows == []
        assert report.total_cost == Decimal("0")
        assert report.total_requests == 0

    async def test_groups_by_caller(self, usage, reports):
        await populate(
            usage,
            record("a", "10", caller="acme-corp"),
            record("b", "5", caller="acme-corp"),
            record("c", "3", caller="globex"),
        )

        report = await reports.spend_by(GroupBy.CALLER, AUG, SEP)

        assert [(r.key, r.total_cost) for r in report.rows] == [
            ("acme-corp", Decimal("15")),
            ("globex", Decimal("3")),
        ]

    async def test_most_expensive_first(self, usage, reports):
        await populate(
            usage,
            record("a", "1", caller="small"),
            record("b", "100", caller="big"),
            record("c", "50", caller="medium"),
        )

        report = await reports.spend_by(GroupBy.CALLER, AUG, SEP)

        assert [r.key for r in report.rows] == ["big", "medium", "small"]

    async def test_groups_by_endpoint_and_model(self, usage, reports):
        await populate(
            usage,
            record("a", "10", endpoint="/v1/summarise", model="gpt-4o"),
            record("b", "5", endpoint="/v1/classify", model="gpt-4o-mini"),
        )

        by_endpoint = await reports.spend_by(GroupBy.ENDPOINT, AUG, SEP)
        by_model = await reports.spend_by(GroupBy.MODEL, AUG, SEP)

        assert {r.key for r in by_endpoint.rows} == {"/v1/summarise", "/v1/classify"}
        assert {r.key for r in by_model.rows} == {"gpt-4o", "gpt-4o-mini"}

    async def test_excludes_rows_outside_the_window(self, usage, reports):
        await populate(
            usage,
            record("in", "10"),
            record("out", "99", occurred_at=SEP + timedelta(days=1)),
        )

        report = await reports.spend_by(GroupBy.CALLER, AUG, SEP)

        assert report.total_cost == Decimal("10")

    async def test_the_window_end_is_exclusive(self, usage, reports):
        await populate(usage, record("boundary", "10", occurred_at=SEP))

        assert (await reports.spend_by(GroupBy.CALLER, AUG, SEP)).total_cost == Decimal(
            "0"
        )

    async def test_filters_narrow_the_report(self, usage, reports):
        await populate(
            usage,
            record("a", "10", caller="acme-corp", model="gpt-4o"),
            record("b", "99", caller="globex", model="gpt-4o"),
        )

        report = await reports.spend_by(
            GroupBy.MODEL, AUG, SEP, SpendFilter(caller="acme-corp")
        )

        assert report.total_cost == Decimal("10")

    async def test_totals_come_from_the_window_not_the_visible_rows(
        self, usage, reports
    ):
        """A truncated report must still tell the truth about the total."""
        await populate(
            usage, *[record(f"r{i}", "10", caller=f"caller-{i}") for i in range(5)]
        )

        report = await reports.spend_by(GroupBy.CALLER, AUG, SEP, limit=2)

        assert len(report.rows) == 2
        assert report.total_cost == Decimal("50")
        assert report.total_requests == 5

    async def test_sub_cent_costs_are_not_rounded_away(self, usage, reports):
        """The phase 2 lesson one layer up: rounding each row before summing
        reports a thousand real requests as costing nothing."""
        await populate(usage, *[record(f"r{i}", "0.000065") for i in range(1000)])

        report = await reports.spend_by(GroupBy.CALLER, AUG, SEP)

        assert report.total_cost == Decimal("0.065000")
        assert report.rows[0].total_cost == Decimal("0.065000")

    async def test_reports_tokens_alongside_cost(self, usage, reports):
        await populate(
            usage,
            record("a", "10", prompt_tokens=100, completion_tokens=50),
            record("b", "10", prompt_tokens=200, completion_tokens=25),
        )

        row = (await reports.spend_by(GroupBy.CALLER, AUG, SEP)).rows[0]

        assert row.prompt_tokens == 300
        assert row.completion_tokens == 75
        assert row.requests == 2

    async def test_cost_per_request(self, usage, reports):
        await populate(usage, record("a", "10"), record("b", "20"))

        row = (await reports.spend_by(GroupBy.CALLER, AUG, SEP)).rows[0]

        assert row.cost_per_request == Decimal("15")


class TestSpendOverTime:
    async def test_buckets_by_day(self, usage, reports):
        await populate(
            usage,
            record("a", "10", occurred_at=datetime(2026, 8, 12, 9, tzinfo=UTC)),
            record("b", "5", occurred_at=datetime(2026, 8, 12, 23, tzinfo=UTC)),
            record("c", "3", occurred_at=datetime(2026, 8, 13, 1, tzinfo=UTC)),
        )

        series = await reports.spend_over_time(Granularity.DAY, AUG, SEP)

        assert [(b.period_start.day, b.total_cost) for b in series.buckets] == [
            (12, Decimal("15")),
            (13, Decimal("3")),
        ]

    async def test_buckets_are_chronological(self, usage, reports):
        await populate(
            usage,
            record("late", "1", occurred_at=datetime(2026, 8, 20, tzinfo=UTC)),
            record("early", "1", occurred_at=datetime(2026, 8, 2, tzinfo=UTC)),
        )

        series = await reports.spend_over_time(Granularity.DAY, AUG, SEP)

        assert [b.period_start.day for b in series.buckets] == [2, 20]

    async def test_weeks_start_on_monday(self, usage, reports):
        # 2026-08-12 is a Wednesday.
        await populate(
            usage, record("a", "10", occurred_at=datetime(2026, 8, 12, tzinfo=UTC))
        )

        series = await reports.spend_over_time(Granularity.WEEK, AUG, SEP)

        assert series.buckets[0].period_start.day == 10

    async def test_months(self, usage, reports):
        await populate(
            usage,
            record("a", "10", occurred_at=datetime(2026, 8, 5, tzinfo=UTC)),
            record("b", "20", occurred_at=datetime(2026, 8, 25, tzinfo=UTC)),
        )

        series = await reports.spend_over_time(
            Granularity.MONTH, AUG, SEP + timedelta(days=40)
        )

        assert len(series.buckets) == 1
        assert series.buckets[0].total_cost == Decimal("30")

    async def test_total_is_the_sum_of_buckets(self, usage, reports):
        await populate(
            usage,
            record("a", "10", occurred_at=datetime(2026, 8, 2, tzinfo=UTC)),
            record("b", "5", occurred_at=datetime(2026, 8, 3, tzinfo=UTC)),
        )

        series = await reports.spend_over_time(Granularity.DAY, AUG, SEP)

        assert series.total_cost == Decimal("15")

    async def test_empty_series(self, reports):
        series = await reports.spend_over_time(Granularity.DAY, AUG, SEP)

        assert series.buckets == []
        assert series.total_cost == Decimal("0")


class TestReportingEndpoints:
    @pytest.fixture
    def usage(self) -> InMemoryUsageRepository:
        return InMemoryUsageRepository()

    @pytest.fixture
    def client(self, settings: Settings, usage: InMemoryUsageRepository) -> TestClient:
        return TestClient(
            build_app(settings, usage=usage), raise_server_exceptions=False
        )

    def seed(self, client):
        for index, (caller, dollars) in enumerate(
            [("acme-corp", "0.90"), ("acme-corp", "0.10"), ("globex", "0.25")]
        ):
            client.post(
                "/usage",
                json={
                    "request_id": f"r{index}",
                    "endpoint": "/v1/summarise",
                    "caller": caller,
                    "model": "gpt-4o",
                    "usage": {
                        "prompt_tokens": int(Decimal(dollars) * 400_000),
                        "completion_tokens": 0,
                    },
                    "occurred_at": "2026-08-12T12:00:00Z",
                },
            )

    def test_spend_by_caller(self, client):
        self.seed(client)

        body = client.get(
            "/reports/spend",
            params={
                "start": "2026-08-01T00:00:00Z",
                "end": "2026-09-01T00:00:00Z",
                "group_by": "caller",
            },
        ).json()

        assert [r["key"] for r in body["rows"]] == ["acme-corp", "globex"]
        assert Decimal(body["total_cost"]) == Decimal("1.25")
        assert body["total_requests"] == 3

    def test_filter_by_caller(self, client):
        self.seed(client)

        body = client.get(
            "/reports/spend",
            params={
                "start": "2026-08-01T00:00:00Z",
                "end": "2026-09-01T00:00:00Z",
                "group_by": "model",
                "caller": "globex",
            },
        ).json()

        assert Decimal(body["total_cost"]) == Decimal("0.25")

    def test_timeseries(self, client):
        self.seed(client)

        body = client.get(
            "/reports/timeseries",
            params={
                "start": "2026-08-01T00:00:00Z",
                "end": "2026-09-01T00:00:00Z",
                "granularity": "day",
            },
        ).json()

        assert len(body["buckets"]) == 1
        assert Decimal(body["total_cost"]) == Decimal("1.25")

    def test_money_renders_plainly(self, client):
        """No 0E-12 in a report full of zeros."""
        body = client.get(
            "/reports/spend",
            params={
                "start": "2026-08-01T00:00:00Z",
                "end": "2026-09-01T00:00:00Z",
            },
        ).json()

        assert body["total_cost"] == "0"

    def test_an_invalid_group_by_is_rejected(self, client):
        response = client.get(
            "/reports/spend",
            params={
                "start": "2026-08-01T00:00:00Z",
                "end": "2026-09-01T00:00:00Z",
                "group_by": "password",
            },
        )

        assert response.status_code == 422
