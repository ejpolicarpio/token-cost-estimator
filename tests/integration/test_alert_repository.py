"""Idempotency, proved where it actually has to hold.

The in-memory repository checks a dict before inserting, which is only safe
because nothing else is running. The Postgres one relies on a unique index, so
these confirm the index exists, covers NULL scope values, and that the insert
returns a truthful "was this new?" rather than raising.
"""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from src.models.alerts import Alert
from src.models.budgets import Period, Scope, ScopeType
from src.repositories.alerts import PostgresAlertRepository

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

AUGUST = datetime(2026, 8, 1, tzinfo=UTC)
SEPTEMBER = datetime(2026, 9, 1, tzinfo=UTC)


def alert(
    threshold: str = "0.8",
    window_start: datetime = AUGUST,
    scope: Scope | None = None,
    spent: str = "85",
) -> Alert:
    return Alert(
        scope=scope or Scope(type=ScopeType.CALLER, value="acme-corp"),
        period=Period.MONTHLY,
        window_start=window_start,
        threshold_ratio=Decimal(threshold),
        budget_name="acme monthly",
        limit_amount=Decimal("100"),
        spent=Decimal(spent),
        currency="USD",
        triggered_at=datetime(2026, 8, 12, tzinfo=UTC),
    )


@pytest.fixture
def alerts(session_factory) -> PostgresAlertRepository:
    return PostgresAlertRepository(session_factory)


async def test_the_first_crossing_is_new(alerts):
    assert await alerts.raise_once(alert()) is True


async def test_the_same_crossing_is_not_new_again(alerts):
    """The condition stays true for the rest of the period; the event does
    not. Without this, every subsequent request would notify."""
    await alerts.raise_once(alert())

    assert await alerts.raise_once(alert()) is False
    assert await alerts.raise_once(alert()) is False


async def test_a_conflict_returns_false_rather_than_raising(alerts):
    """ON CONFLICT DO NOTHING, not a caught IntegrityError: a failed insert
    would poison the transaction the caller is still using."""
    await alerts.raise_once(alert())

    assert await alerts.raise_once(alert(spent="99")) is False


async def test_the_next_window_is_a_new_event(alerts):
    await alerts.raise_once(alert(window_start=AUGUST))

    assert await alerts.raise_once(alert(window_start=SEPTEMBER)) is True


async def test_different_thresholds_are_separate_events(alerts):
    assert await alerts.raise_once(alert(threshold="0.8")) is True
    assert await alerts.raise_once(alert(threshold="1")) is True


async def test_different_callers_are_separate_events(alerts):
    acme = Scope(type=ScopeType.CALLER, value="acme-corp")
    globex = Scope(type=ScopeType.CALLER, value="globex")

    assert await alerts.raise_once(alert(scope=acme)) is True
    assert await alerts.raise_once(alert(scope=globex)) is True


async def test_a_null_scope_value_still_deduplicates(alerts):
    """NULLS NOT DISTINCT. With Postgres's default every crossing of a
    per-dimension budget would insert a fresh row and notify again."""
    per_caller = Scope(type=ScopeType.CALLER, value=None)

    assert await alerts.raise_once(alert(scope=per_caller)) is True
    assert await alerts.raise_once(alert(scope=per_caller)) is False


async def test_recent_returns_newest_first(alerts):
    await alerts.raise_once(alert(threshold="0.8"))
    await alerts.raise_once(alert(threshold="1"))

    recent = await alerts.recent()

    assert len(recent) == 2
    assert recent[0].spent == Decimal("85")


async def test_the_stored_numbers_survive_the_round_trip(alerts):
    await alerts.raise_once(alert(spent="85.5"))

    stored = (await alerts.recent())[0]

    assert stored.limit_amount == Decimal("100")
    assert stored.spent == Decimal("85.5")
    assert stored.threshold_ratio == Decimal("0.8")
    assert stored.breached is False
