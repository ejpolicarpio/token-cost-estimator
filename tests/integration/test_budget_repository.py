"""What only the database can prove about budgets.

The fast suite checks the decision logic. These check the SQL: that the spend
aggregate filters and sums correctly, and that the unique constraint really
does stop two budgets claiming the same scope.
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.exc import IntegrityError

from src.models.budgets import (
    Budget,
    Enforcement,
    Period,
    Scope,
    ScopeType,
)
from src.models.pricing import Cost, TokenUsage
from src.models.recording import RecordedUsage
from src.repositories.budgets import PostgresBudgetRepository
from src.repositories.usage import PostgresUsageRepository

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

NOW = datetime(2026, 8, 12, 12, 0, tzinfo=UTC)
MONTH = (datetime(2026, 8, 1, tzinfo=UTC), datetime(2026, 9, 1, tzinfo=UTC))


def usage_row(
    request_id: str,
    total: str,
    caller: str = "acme-corp",
    endpoint: str = "/v1/summarise",
    occurred_at: datetime = NOW,
) -> RecordedUsage:
    return RecordedUsage(
        request_id=request_id,
        endpoint=endpoint,
        caller=caller,
        model="gpt-4o",
        provider="openai",
        occurred_at=occurred_at,
        status_code=200,
        usage=TokenUsage(prompt_tokens=1000, completion_tokens=0),
        currency="USD",
        input_rate=Decimal("2.50"),
        cached_input_rate=Decimal("1.25"),
        output_rate=Decimal("10.00"),
        price_effective_from=NOW.date(),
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


@pytest.fixture
def budgets(session_factory) -> PostgresBudgetRepository:
    return PostgresBudgetRepository(session_factory)


class TestSpendAggregate:
    async def test_sums_nothing_to_zero_not_null(self, usage):
        """SUM over no rows is NULL in SQL; a budget check against None would
        crash on a scope that has not spent yet."""
        spent = await usage.spend(Scope(type=ScopeType.GLOBAL), *MONTH)

        assert spent == Decimal("0")

    async def test_sums_within_the_window(self, usage):
        await usage.record(usage_row("r1", "10.00"))
        await usage.record(usage_row("r2", "5.50"))

        assert await usage.spend(Scope(type=ScopeType.GLOBAL), *MONTH) == Decimal(
            "15.50"
        )

    async def test_excludes_rows_outside_the_window(self, usage):
        await usage.record(usage_row("in", "10.00"))
        await usage.record(
            usage_row("out", "99.00", occurred_at=MONTH[1] + timedelta(days=1))
        )

        assert await usage.spend(Scope(type=ScopeType.GLOBAL), *MONTH) == Decimal(
            "10.00"
        )

    async def test_the_window_end_is_exclusive(self, usage):
        await usage.record(usage_row("boundary", "7.00", occurred_at=MONTH[1]))

        assert await usage.spend(Scope(type=ScopeType.GLOBAL), *MONTH) == Decimal("0")

    async def test_the_window_start_is_inclusive(self, usage):
        await usage.record(usage_row("boundary", "7.00", occurred_at=MONTH[0]))

        assert await usage.spend(Scope(type=ScopeType.GLOBAL), *MONTH) == Decimal(
            "7.00"
        )

    async def test_filters_by_caller(self, usage):
        await usage.record(usage_row("a", "10.00", caller="acme-corp"))
        await usage.record(usage_row("b", "99.00", caller="globex"))

        spent = await usage.spend(
            Scope(type=ScopeType.CALLER, value="acme-corp"), *MONTH
        )

        assert spent == Decimal("10.00")

    async def test_filters_by_endpoint(self, usage):
        await usage.record(usage_row("a", "10.00", endpoint="/v1/summarise"))
        await usage.record(usage_row("b", "99.00", endpoint="/v1/classify"))

        spent = await usage.spend(
            Scope(type=ScopeType.ENDPOINT, value="/v1/summarise"), *MONTH
        )

        assert spent == Decimal("10.00")

    async def test_sub_cent_costs_survive_summation(self, usage):
        """A thousand requests at $0.000065 is $0.065, not $0."""
        for index in range(10):
            await usage.record(usage_row(f"tiny{index}", "0.000065"))

        assert await usage.spend(Scope(type=ScopeType.GLOBAL), *MONTH) == Decimal(
            "0.000650"
        )


class TestBudgetStorage:
    async def test_round_trips_a_budget(self, budgets):
        await budgets.add(
            Budget(
                name="acme monthly",
                scope=Scope(type=ScopeType.CALLER, value="acme-corp"),
                period=Period.MONTHLY,
                limit_amount=Decimal("100"),
                enforcement=Enforcement.HARD,
            )
        )

        stored = await budgets.all()

        assert len(stored) == 1
        assert stored[0].limit_amount == Decimal("100")
        assert stored[0].enforcement is Enforcement.HARD

    async def test_for_request_selects_applicable_budgets_only(self, budgets):
        await budgets.add(
            Budget(
                name="acme",
                scope=Scope(type=ScopeType.CALLER, value="acme-corp"),
                period=Period.MONTHLY,
                limit_amount=Decimal("100"),
            )
        )
        await budgets.add(
            Budget(
                name="globex",
                scope=Scope(type=ScopeType.CALLER, value="globex"),
                period=Period.MONTHLY,
                limit_amount=Decimal("50"),
            )
        )
        await budgets.add(
            Budget(
                name="everything",
                scope=Scope(type=ScopeType.GLOBAL),
                period=Period.MONTHLY,
                limit_amount=Decimal("1000"),
            )
        )

        applicable = await budgets.for_request("acme-corp", "/v1/summarise", "gpt-4o")

        assert {b.name for b in applicable} == {"acme", "everything"}

    async def test_two_budgets_cannot_claim_the_same_scope_and_period(self, budgets):
        """NULLS NOT DISTINCT: without it Postgres treats two NULL scope_values
        as different rows, and every request would be judged twice."""
        template = Budget(
            name="per-caller",
            scope=Scope(type=ScopeType.CALLER),
            period=Period.MONTHLY,
            limit_amount=Decimal("100"),
        )

        await budgets.add(template)

        with pytest.raises(IntegrityError):
            await budgets.add(template.model_copy(update={"name": "duplicate"}))
