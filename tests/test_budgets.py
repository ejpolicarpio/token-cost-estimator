from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from src.configuration import Settings
from src.factory import create_app
from src.models.budgets import (
    Budget,
    Enforcement,
    Outcome,
    Period,
    Scope,
    ScopeType,
)
from src.models.counting import Message
from src.models.pricing import TokenUsage
from src.models.recording import UsageEvent
from src.repositories.budgets import InMemoryBudgetRepository
from src.repositories.prices import InMemoryPriceRepository
from src.repositories.usage import InMemoryUsageRepository
from src.services.budgets import BudgetService, combine, judge, window_for
from src.services.clock import FrozenClock
from src.services.estimation import EstimationService
from src.services.forecasting import NoForecaster
from src.services.recording import RecordingService

NOW = datetime(2026, 8, 12, 15, 30, tzinfo=UTC)
WINDOW = (datetime(2026, 8, 1, tzinfo=UTC), datetime(2026, 9, 1, tzinfo=UTC))


def budget(
    limit: str = "100",
    enforcement: Enforcement = Enforcement.HARD,
    scope: Scope | None = None,
    period: Period = Period.MONTHLY,
    warn_at: str = "0.8",
) -> Budget:
    return Budget(
        name="test",
        scope=scope or Scope(type=ScopeType.CALLER),
        period=period,
        limit_amount=Decimal(limit),
        enforcement=enforcement,
        warn_at_ratio=Decimal(warn_at),
    )


class TestPeriodWindows:
    @pytest.mark.parametrize(
        ("period", "start", "end"),
        [
            (Period.DAILY, "2026-08-12T00:00:00+00:00", "2026-08-13T00:00:00+00:00"),
            # 2026-08-12 is a Wednesday, so the week starts Monday the 10th.
            (Period.WEEKLY, "2026-08-10T00:00:00+00:00", "2026-08-17T00:00:00+00:00"),
            (Period.MONTHLY, "2026-08-01T00:00:00+00:00", "2026-09-01T00:00:00+00:00"),
        ],
    )
    def test_windows(self, period, start, end):
        got_start, got_end = window_for(period, NOW)

        assert got_start.isoformat() == start
        assert got_end.isoformat() == end

    def test_month_end_rolls_over_correctly(self):
        start, end = window_for(Period.MONTHLY, datetime(2026, 12, 31, tzinfo=UTC))

        assert start.isoformat() == "2026-12-01T00:00:00+00:00"
        assert end.isoformat() == "2027-01-01T00:00:00+00:00"

    def test_february_is_handled(self):
        start, end = window_for(Period.MONTHLY, datetime(2026, 2, 15, tzinfo=UTC))

        assert end.isoformat() == "2026-03-01T00:00:00+00:00"

    def test_windows_are_half_open_so_an_instant_belongs_to_one(self):
        """Midnight belongs to the new day, not to both or neither."""
        _, end = window_for(Period.DAILY, datetime(2026, 8, 12, tzinfo=UTC))
        start, _ = window_for(Period.DAILY, datetime(2026, 8, 13, tzinfo=UTC))

        assert end == start

    def test_a_non_utc_instant_is_converted_not_assumed(self):
        from datetime import timedelta, timezone

        # 01:00 on the 13th in UTC+3 is 22:00 on the 12th in UTC.
        tokyo_ish = datetime(2026, 8, 13, 1, 0, tzinfo=timezone(timedelta(hours=3)))
        start, _ = window_for(Period.DAILY, tokyo_ish)

        assert start.isoformat() == "2026-08-12T00:00:00+00:00"


class TestJudge:
    def test_allows_when_well_under(self):
        verdict = judge(budget("100"), Decimal("10"), Decimal("1"), WINDOW)

        assert verdict.outcome is Outcome.ALLOW

    def test_warns_at_the_threshold(self):
        verdict = judge(budget("100"), Decimal("79"), Decimal("1"), WINDOW)

        assert verdict.outcome is Outcome.WARN

    def test_hard_limit_denies_when_the_ceiling_would_breach(self):
        verdict = judge(
            budget("100", Enforcement.HARD), Decimal("99"), Decimal("2"), WINDOW
        )

        assert verdict.outcome is Outcome.DENY

    def test_soft_limit_warns_instead_of_denying(self):
        verdict = judge(
            budget("100", Enforcement.SOFT), Decimal("99"), Decimal("2"), WINDOW
        )

        assert verdict.outcome is Outcome.WARN

    def test_a_hard_limit_cannot_be_guaranteed_without_a_ceiling(self):
        """The consequence of phase 3: no max_tokens means no upper bound, so
        a hard limit has nothing to check against and says so."""
        verdict = judge(budget("100", Enforcement.HARD), Decimal("10"), None, WINDOW)

        assert verdict.outcome is Outcome.INDETERMINATE
        assert "max_tokens" in verdict.reason

    def test_a_soft_limit_without_a_ceiling_judges_on_spend_so_far(self):
        under = judge(budget("100", Enforcement.SOFT), Decimal("10"), None, WINDOW)
        over = judge(budget("100", Enforcement.SOFT), Decimal("85"), None, WINDOW)

        assert under.outcome is Outcome.ALLOW
        assert over.outcome is Outcome.WARN

    def test_exactly_at_the_limit_is_allowed_not_denied(self):
        """The limit is what you may spend, not what you must stay below."""
        verdict = judge(budget("100"), Decimal("99"), Decimal("1"), WINDOW)

        assert verdict.outcome is not Outcome.DENY

    def test_reports_remaining_and_ratio(self):
        verdict = judge(budget("100"), Decimal("25"), Decimal("1"), WINDOW)

        assert verdict.remaining == Decimal("75")
        assert verdict.used_ratio == Decimal("0.25")


class TestCombine:
    def test_no_budgets_allows(self):
        assert combine([]) is Outcome.ALLOW

    def test_the_most_restrictive_wins(self):
        allow = judge(budget("100"), Decimal("1"), Decimal("1"), WINDOW)
        deny = judge(budget("10", Enforcement.HARD), Decimal("9"), Decimal("5"), WINDOW)

        assert combine([allow, deny]) is Outcome.DENY

    def test_deny_outranks_indeterminate(self):
        indeterminate = judge(
            budget("100", Enforcement.HARD), Decimal("1"), None, WINDOW
        )
        deny = judge(budget("10", Enforcement.HARD), Decimal("9"), Decimal("5"), WINDOW)

        assert combine([indeterminate, deny]) is Outcome.DENY

    def test_indeterminate_outranks_warn(self):
        warn = judge(
            budget("100", Enforcement.SOFT), Decimal("85"), Decimal("1"), WINDOW
        )
        indeterminate = judge(
            budget("100", Enforcement.HARD), Decimal("1"), None, WINDOW
        )

        assert combine([warn, indeterminate]) is Outcome.INDETERMINATE


class TestBudgetService:
    @pytest.fixture
    def usage(self) -> InMemoryUsageRepository:
        return InMemoryUsageRepository()

    @pytest.fixture
    def prices(self, settings: Settings) -> InMemoryPriceRepository:
        return InMemoryPriceRepository.from_directory(settings.PRICE_DIR)

    def service(self, registry, prices, usage, budgets) -> BudgetService:
        return BudgetService(
            budgets=InMemoryBudgetRepository(budgets),
            usage=usage,
            estimator=EstimationService(
                counters=registry,
                prices=prices,
                forecaster=NoForecaster(),
                clock=FrozenClock(NOW.date()),
            ),
            clock=FrozenClock(NOW.date()),
        )

    async def spend(self, prices, usage, amount_tokens: int, caller="acme-corp"):
        recorder = RecordingService(prices=prices, usage=usage)
        await recorder.record(
            UsageEvent(
                request_id=f"req_{caller}_{amount_tokens}",
                endpoint="/v1/summarise",
                caller=caller,
                model="gpt-4o",
                usage=TokenUsage(prompt_tokens=amount_tokens, completion_tokens=0),
                occurred_at=NOW,
            )
        )

    async def check(self, service, max_tokens=512, caller="acme-corp"):
        return await service.check(
            caller=caller,
            endpoint="/v1/summarise",
            model="gpt-4o",
            messages=[Message(role="user", content="Explain what a hash map is.")],
            max_tokens=max_tokens,
            now=NOW,
        )

    async def test_no_budgets_means_allowed(self, registry, prices, usage):
        decision = await self.check(self.service(registry, prices, usage, []))

        assert decision.outcome is Outcome.ALLOW
        assert decision.verdicts == []

    async def test_spend_counts_towards_the_budget(self, registry, prices, usage):
        # 40,000,000 prompt tokens of gpt-4o at $2.50/1M = $100.
        await self.spend(prices, usage, 40_000_000)
        service = self.service(registry, prices, usage, [budget("100")])

        decision = await self.check(service)

        assert decision.outcome is Outcome.DENY
        assert decision.verdicts[0].spent == Decimal("100")

    async def test_another_callers_spend_does_not_count(self, registry, prices, usage):
        """A per-caller budget must not be consumed by someone else."""
        await self.spend(prices, usage, 40_000_000, caller="globex")
        service = self.service(registry, prices, usage, [budget("100")])

        decision = await self.check(service, caller="acme-corp")

        assert decision.outcome is Outcome.ALLOW
        assert decision.verdicts[0].spent == Decimal("0")

    async def test_a_global_budget_counts_everyone(self, registry, prices, usage):
        await self.spend(prices, usage, 40_000_000, caller="globex")
        service = self.service(
            registry,
            prices,
            usage,
            [budget("100", scope=Scope(type=ScopeType.GLOBAL))],
        )

        decision = await self.check(service, caller="acme-corp")

        assert decision.outcome is Outcome.DENY

    async def test_uncapped_request_is_indeterminate_under_a_hard_budget(
        self, registry, prices, usage
    ):
        service = self.service(registry, prices, usage, [budget("100")])

        decision = await self.check(service, max_tokens=None)

        assert decision.outcome is Outcome.INDETERMINATE
        assert decision.allowed is False

    async def test_the_decision_carries_the_estimate(self, registry, prices, usage):
        service = self.service(registry, prices, usage, [budget("100")])

        decision = await self.check(service)

        assert decision.estimate.prompt.tokens.total > 0
        assert decision.estimate.max_total is not None


class TestBudgetEndpoints:
    @pytest.fixture
    def client(self, settings: Settings) -> TestClient:
        return TestClient(
            create_app(
                settings,
                usage=InMemoryUsageRepository(),
                budgets=InMemoryBudgetRepository(),
                clock=FrozenClock(NOW.date()),
            ),
            raise_server_exceptions=False,
        )

    def test_creates_and_lists_budgets(self, client):
        created = client.post(
            "/budgets",
            json={
                "name": "acme monthly",
                "scope": {"type": "caller", "value": "acme-corp"},
                "period": "monthly",
                "limit_amount": "100",
                "enforcement": "hard",
            },
        )

        assert created.status_code == 201
        assert len(client.get("/budgets").json()) == 1

    def test_check_allows_when_nothing_spent(self, client):
        client.post(
            "/budgets",
            json={
                "name": "acme monthly",
                "scope": {"type": "caller", "value": "acme-corp"},
                "period": "monthly",
                "limit_amount": "100",
                "enforcement": "hard",
            },
        )

        response = client.post(
            "/budgets/check",
            json={
                "caller": "acme-corp",
                "endpoint": "/v1/summarise",
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 512,
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["outcome"] == "allow"
        assert body["allowed"] is True

    def test_check_denies_a_tiny_hard_budget(self, client):
        client.post(
            "/budgets",
            json={
                "name": "tiny",
                "scope": {"type": "global"},
                "period": "monthly",
                "limit_amount": "0.000001",
                "enforcement": "hard",
            },
        )

        body = client.post(
            "/budgets/check",
            json={
                "caller": "acme-corp",
                "endpoint": "/v1/summarise",
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 512,
            },
        ).json()

        assert body["outcome"] == "deny"
        assert body["allowed"] is False

    def test_a_negative_limit_is_rejected(self, client):
        response = client.post(
            "/budgets",
            json={
                "name": "bad",
                "scope": {"type": "global"},
                "period": "monthly",
                "limit_amount": "-1",
                "enforcement": "hard",
            },
        )

        assert response.status_code == 422
