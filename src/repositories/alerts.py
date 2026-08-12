from datetime import datetime
from typing import Protocol

from sqlalchemy import desc, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.models.alerts import Alert
from src.models.budgets import Period, Scope, ScopeType
from src.models.tables import Alert as AlertRow


class AlertRepository(Protocol):
    async def raise_once(self, alert: Alert) -> bool:
        """Record the crossing. Returns True only the first time.

        The return value decides whether anyone is notified, so this is the
        single point where "have we already said this?" is answered.
        """
        ...

    async def recent(self, limit: int = 50) -> list[Alert]: ...


def _key(alert: Alert) -> tuple:
    return (
        alert.scope.type.value,
        alert.scope.value,
        alert.period.value,
        alert.window_start,
        alert.threshold_ratio,
    )


def _to_row(alert: Alert) -> dict:
    return {
        "scope_type": alert.scope.type.value,
        "scope_value": alert.scope.value,
        "period": alert.period.value,
        "window_start": alert.window_start,
        "threshold_ratio": alert.threshold_ratio,
        "budget_name": alert.budget_name,
        "limit_amount": alert.limit_amount,
        "spent": alert.spent,
        "currency": alert.currency,
        "triggered_at": alert.triggered_at,
    }


def _from_row(row: AlertRow) -> Alert:
    return Alert(
        scope=Scope(type=ScopeType(row.scope_type), value=row.scope_value),
        period=Period(row.period),
        window_start=row.window_start,
        threshold_ratio=row.threshold_ratio,
        budget_name=row.budget_name,
        limit_amount=row.limit_amount,
        spent=row.spent,
        currency=row.currency,
        triggered_at=row.triggered_at,
    )


class PostgresAlertRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def raise_once(self, alert: Alert) -> bool:
        """Insert first, notify only if the insert won.

        Two requests crossing the same threshold at the same moment both see
        the same spend, so both would notify. Letting the unique index
        arbitrate means exactly one insert succeeds, and only that one sends.
        Checking first and inserting after would let both through.
        """
        async with self._session_factory() as session:
            statement = (
                insert(AlertRow)
                .values(**_to_row(alert))
                .on_conflict_do_nothing(constraint="uq_alert_scope_window_threshold")
                .returning(AlertRow.id)
            )

            inserted = (await session.execute(statement)).scalar_one_or_none()
            await session.commit()

            return inserted is not None

    async def recent(self, limit: int = 50) -> list[Alert]:
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(AlertRow)
                        .order_by(desc(AlertRow.triggered_at))
                        .limit(limit)
                    )
                )
                .scalars()
                .all()
            )

            return [_from_row(row) for row in rows]


class InMemoryAlertRepository:
    def __init__(self) -> None:
        self.alerts: dict[tuple, Alert] = {}

    async def raise_once(self, alert: Alert) -> bool:
        key = _key(alert)

        if key in self.alerts:
            return False

        self.alerts[key] = alert

        return True

    async def recent(self, limit: int = 50) -> list[Alert]:
        ordered = sorted(
            self.alerts.values(), key=lambda a: a.triggered_at, reverse=True
        )

        return ordered[:limit]


def window_key(scope: Scope, period: Period, window_start: datetime) -> tuple:
    """Exposed for tests that want to assert on what was stored."""
    return (scope.type.value, scope.value, period.value, window_start)
