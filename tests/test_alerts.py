from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from src.configuration import Settings
from src.models.budgets import Budget, Enforcement, Period, Scope, ScopeType
from src.models.pricing import TokenUsage
from src.models.recording import UsageEvent
from src.repositories.alerts import InMemoryAlertRepository
from src.repositories.budgets import InMemoryBudgetRepository
from src.repositories.prices import InMemoryPriceRepository
from src.repositories.usage import InMemoryUsageRepository
from src.services.alerts import AlertService, crossed, thresholds_for
from src.services.clock import FrozenClock
from src.services.notifications import CollectingNotifier
from src.services.recording import RecordingService
from tests.conftest import build_app

NOW = datetime(2026, 8, 12, 15, 30, tzinfo=UTC)
#: 40,000,000 prompt tokens of gpt-4o at $2.50/1M is exactly $100.
TOKENS_PER_DOLLAR = 400_000


def budget(
    limit: str = "100",
    warn_at: str = "0.8",
    scope: Scope | None = None,
    period: Period = Period.MONTHLY,
) -> Budget:
    return Budget(
        name="acme monthly",
        scope=scope or Scope(type=ScopeType.CALLER, value="acme-corp"),
        period=period,
        limit_amount=Decimal(limit),
        enforcement=Enforcement.HARD,
        warn_at_ratio=Decimal(warn_at),
    )


class TestThresholds:
    def test_the_limit_is_always_a_threshold(self):
        assert thresholds_for(budget(warn_at="0.5")) == [Decimal("0.5"), Decimal(1)]

    def test_a_warn_ratio_of_one_is_not_duplicated(self):
        """Otherwise the same crossing would raise two alerts under one name."""
        assert thresholds_for(budget(warn_at="1")) == [Decimal(1)]

    def test_thresholds_are_ascending(self):
        assert thresholds_for(budget(warn_at="0.9")) == [Decimal("0.9"), Decimal(1)]

    @pytest.mark.parametrize(
        ("spent", "threshold", "expected"),
        [
            ("79", "0.8", False),
            ("80", "0.8", True),  # at the threshold counts as crossed
            ("81", "0.8", True),
            ("99", "1", False),
            ("100", "1", True),
        ],
    )
    def test_crossed(self, spent, threshold, expected):
        assert crossed(Decimal(spent), budget("100"), Decimal(threshold)) is expected


class TestAlertService:
    @pytest.fixture
    def usage(self) -> InMemoryUsageRepository:
        return InMemoryUsageRepository()

    @pytest.fixture
    def alerts(self) -> InMemoryAlertRepository:
        return InMemoryAlertRepository()

    @pytest.fixture
    def notifier(self) -> CollectingNotifier:
        return CollectingNotifier()

    @pytest.fixture
    def prices(self, settings: Settings) -> InMemoryPriceRepository:
        return InMemoryPriceRepository.from_directory(settings.PRICE_DIR)

    def service(self, budgets, usage, alerts, notifier) -> AlertService:
        return AlertService(
            budgets=InMemoryBudgetRepository(budgets),
            usage=usage,
            alerts=alerts,
            notifier=notifier,
        )

    async def spend(self, prices, usage, dollars: str, at=NOW, caller="acme-corp"):
        tokens = int(Decimal(dollars) * TOKENS_PER_DOLLAR)
        await RecordingService(prices=prices, usage=usage).record(
            UsageEvent(
                request_id=f"req_{caller}_{dollars}_{at.isoformat()}",
                endpoint="/v1/summarise",
                caller=caller,
                model="gpt-4o",
                usage=TokenUsage(prompt_tokens=tokens, completion_tokens=0),
                occurred_at=at,
            )
        )

    async def test_no_alert_below_the_threshold(self, prices, usage, alerts, notifier):
        await self.spend(prices, usage, "50")
        service = self.service([budget()], usage, alerts, notifier)

        raised = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)

        assert raised == []
        assert notifier.sent == []

    async def test_alert_when_the_warn_threshold_is_crossed(
        self, prices, usage, alerts, notifier
    ):
        await self.spend(prices, usage, "85")
        service = self.service([budget()], usage, alerts, notifier)

        raised = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)

        assert len(raised) == 1
        assert raised[0].threshold_ratio == Decimal("0.8")
        assert raised[0].breached is False
        assert len(notifier.sent) == 1

    async def test_crossing_the_limit_raises_both_thresholds_at_once(
        self, prices, usage, alerts, notifier
    ):
        """A single large request can jump past both. Neither is a duplicate."""
        await self.spend(prices, usage, "120")
        service = self.service([budget()], usage, alerts, notifier)

        raised = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)

        assert [a.threshold_ratio for a in raised] == [Decimal("0.8"), Decimal(1)]
        assert raised[1].breached is True

    async def test_the_same_threshold_fires_only_once(
        self, prices, usage, alerts, notifier
    ):
        """The whole point. A naive check fires on every request after the
        crossing, because spend stays above the threshold all period."""
        await self.spend(prices, usage, "85")
        service = self.service([budget()], usage, alerts, notifier)

        first = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)
        second = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)
        third = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)

        assert len(first) == 1
        assert second == []
        assert third == []
        assert len(notifier.sent) == 1

    async def test_more_spend_in_the_same_window_does_not_re_alert(
        self, prices, usage, alerts, notifier
    ):
        service = self.service([budget()], usage, alerts, notifier)

        await self.spend(prices, usage, "85")
        await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)
        await self.spend(prices, usage, "5", at=NOW + timedelta(hours=1))
        again = await service.evaluate(
            "acme-corp", "/v1/summarise", "gpt-4o", NOW + timedelta(hours=1)
        )

        assert again == []
        assert len(notifier.sent) == 1

    async def test_the_next_period_alerts_again(self, prices, usage, alerts, notifier):
        """Crossing 80% in September is a new event, not a duplicate. The
        window is what makes the idempotency key distinct."""
        service = self.service([budget()], usage, alerts, notifier)

        await self.spend(prices, usage, "85")
        await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)

        september = datetime(2026, 9, 5, tzinfo=UTC)
        await self.spend(prices, usage, "85", at=september)
        next_month = await service.evaluate(
            "acme-corp", "/v1/summarise", "gpt-4o", september
        )

        assert len(next_month) == 1
        assert len(notifier.sent) == 2

    async def test_another_caller_has_its_own_alert(
        self, prices, usage, alerts, notifier
    ):
        per_caller = budget(scope=Scope(type=ScopeType.CALLER))
        service = self.service([per_caller], usage, alerts, notifier)

        await self.spend(prices, usage, "85", caller="acme-corp")
        await self.spend(prices, usage, "85", caller="globex")

        acme = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)
        globex = await service.evaluate("globex", "/v1/summarise", "gpt-4o", NOW)

        assert len(acme) == 1
        assert len(globex) == 1

    async def test_a_failed_notification_does_not_lose_the_record(
        self, prices, usage, alerts
    ):
        """Delivery is best effort; the crossing is already recorded."""

        class Broken:
            async def send(self, alert):
                raise RuntimeError("smtp is down")

        await self.spend(prices, usage, "85")
        service = self.service([budget()], usage, alerts, Broken())

        raised = await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW)

        assert len(raised) == 1
        assert len(alerts.alerts) == 1

    async def test_alert_carries_the_numbers_that_triggered_it(
        self, prices, usage, alerts, notifier
    ):
        await self.spend(prices, usage, "85")
        service = self.service([budget()], usage, alerts, notifier)

        alert = (await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW))[0]

        assert alert.spent == Decimal("85")
        assert alert.limit_amount == Decimal("100")
        assert alert.threshold_amount == Decimal("80.0")
        assert "acme monthly" in alert.summary()

    async def test_the_summary_reads_as_money_not_notation(
        self, prices, usage, alerts, notifier
    ):
        """normalize() alone renders 80% as 8E+1 and $100 as 1E+2 -- the same
        trap src/models/money.py exists to avoid."""
        await self.spend(prices, usage, "85")
        service = self.service([budget()], usage, alerts, notifier)

        summary = (await service.evaluate("acme-corp", "/v1/summarise", "gpt-4o", NOW))[
            0
        ].summary()

        assert "E+" not in summary
        assert "crossing 80% of the 100 USD monthly limit" in summary
        assert "spent 85 USD" in summary


class TestAlertsThroughTheApi:
    @pytest.fixture
    def notifier(self) -> CollectingNotifier:
        return CollectingNotifier()

    @pytest.fixture
    def client(self, settings: Settings, notifier: CollectingNotifier) -> TestClient:
        return TestClient(
            build_app(settings, notifier=notifier, clock=FrozenClock(NOW.date())),
            raise_server_exceptions=False,
        )

    def add_budget(self, client, limit="1.00"):
        return client.post(
            "/budgets",
            json={
                "name": "acme monthly",
                "scope": {"type": "caller", "value": "acme-corp"},
                "period": "monthly",
                "limit_amount": limit,
                "enforcement": "hard",
            },
        )

    def record(self, client, request_id, dollars="0.85"):
        return client.post(
            "/usage",
            json={
                "request_id": request_id,
                "endpoint": "/v1/summarise",
                "caller": "acme-corp",
                "model": "gpt-4o",
                "usage": {
                    "prompt_tokens": int(Decimal(dollars) * TOKENS_PER_DOLLAR),
                    "completion_tokens": 0,
                },
                "occurred_at": NOW.isoformat(),
            },
        )

    def test_recording_raises_an_alert(self, client, notifier):
        self.add_budget(client)

        body = self.record(client, "r1").json()

        assert len(body["alerts"]) == 1
        assert body["alerts"][0]["threshold_ratio"] == "0.8"
        assert len(notifier.sent) == 1

    def test_a_second_request_does_not_re_alert(self, client, notifier):
        self.add_budget(client)

        self.record(client, "r1")
        second = self.record(client, "r2", dollars="0.01").json()

        assert second["alerts"] == []
        assert len(notifier.sent) == 1

    def test_a_replayed_record_raises_nothing(self, client, notifier):
        self.add_budget(client)

        self.record(client, "r1")
        replay = self.record(client, "r1")

        assert replay.status_code == 200
        assert replay.json()["alerts"] == []
        assert len(notifier.sent) == 1

    def test_alerts_are_listed(self, client):
        self.add_budget(client)
        self.record(client, "r1")

        listed = client.get("/alerts").json()

        assert len(listed) == 1
        assert listed[0]["budget_name"] == "acme monthly"

    def test_no_budget_means_no_alerts(self, client, notifier):
        body = self.record(client, "r1").json()

        assert body["alerts"] == []
        assert notifier.sent == []
