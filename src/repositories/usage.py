from datetime import datetime
from decimal import Decimal
from typing import Protocol

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.models.budgets import Scope, ScopeType
from src.models.pricing import Cost, TokenUsage
from src.models.recording import RecordedUsage
from src.models.tables import UsageRecord

#: Maps a scope dimension onto the column that carries it.
SCOPE_COLUMNS = {
    ScopeType.CALLER: UsageRecord.caller,
    ScopeType.ENDPOINT: UsageRecord.endpoint,
    ScopeType.MODEL: UsageRecord.model,
}


class UsageRepository(Protocol):
    async def record(self, usage: RecordedUsage) -> tuple[RecordedUsage, bool]:
        """Store a record. Returns (stored, created); created is False when
        this request_id was already present."""
        ...

    async def get(self, request_id: str) -> RecordedUsage | None: ...

    async def spend(self, scope: Scope, start: datetime, end: datetime) -> Decimal:
        """Total cost in [start, end) for one scope."""
        ...


def _to_row(usage: RecordedUsage) -> dict:
    return {
        "request_id": usage.request_id,
        "endpoint": usage.endpoint,
        "caller": usage.caller,
        "model": usage.model,
        "provider": usage.provider,
        "occurred_at": usage.occurred_at,
        "status_code": usage.status_code,
        "prompt_tokens": usage.usage.prompt_tokens,
        "cached_prompt_tokens": usage.usage.cached_prompt_tokens,
        "completion_tokens": usage.usage.completion_tokens,
        "currency": usage.currency,
        "input_rate": usage.input_rate,
        "cached_input_rate": usage.cached_input_rate,
        "output_rate": usage.output_rate,
        "price_effective_from": usage.price_effective_from,
        "input_cost": usage.cost.input_cost,
        "cached_input_cost": usage.cost.cached_input_cost,
        "output_cost": usage.cost.output_cost,
        "total_cost": usage.cost.total,
    }


def _from_row(row: UsageRecord) -> RecordedUsage:
    return RecordedUsage(
        request_id=row.request_id,
        endpoint=row.endpoint,
        caller=row.caller,
        model=row.model,
        provider=row.provider,
        occurred_at=row.occurred_at,
        status_code=row.status_code,
        usage=TokenUsage(
            prompt_tokens=row.prompt_tokens,
            cached_prompt_tokens=row.cached_prompt_tokens,
            completion_tokens=row.completion_tokens,
        ),
        currency=row.currency,
        input_rate=row.input_rate,
        cached_input_rate=row.cached_input_rate,
        output_rate=row.output_rate,
        price_effective_from=row.price_effective_from,
        cost=Cost(
            currency=row.currency,
            input_cost=row.input_cost,
            cached_input_cost=row.cached_input_cost,
            output_cost=row.output_cost,
        ),
    )


class PostgresUsageRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def record(self, usage: RecordedUsage) -> tuple[RecordedUsage, bool]:
        """Idempotent by request_id.

        ON CONFLICT DO NOTHING rather than a SELECT-then-INSERT: two concurrent
        retries of the same request would both see nothing and both insert,
        and the unique index would turn the loser into a 500. Here the loser
        simply reads back what the winner wrote.
        """
        async with self._session_factory() as session:
            statement = (
                insert(UsageRecord)
                .values(**_to_row(usage))
                .on_conflict_do_nothing(index_elements=["request_id"])
                .returning(UsageRecord)
            )

            inserted = (await session.execute(statement)).scalar_one_or_none()
            await session.commit()

            if inserted is not None:
                return _from_row(inserted), True

            existing = await self._select(session, usage.request_id)

            # The row must exist: the conflict says so. If it does not, the
            # unique index is not the one we think it is.
            assert existing is not None, (
                f"conflict on {usage.request_id!r} but no row found"
            )

            return existing, False

    async def get(self, request_id: str) -> RecordedUsage | None:
        async with self._session_factory() as session:
            return await self._select(session, request_id)

    async def spend(self, scope: Scope, start: datetime, end: datetime) -> Decimal:
        async with self._session_factory() as session:
            # coalesce, because SUM over no rows is NULL and a budget check
            # against None would crash on a scope that has not spent yet.
            statement = select(
                func.coalesce(func.sum(UsageRecord.total_cost), 0)
            ).where(UsageRecord.occurred_at >= start, UsageRecord.occurred_at < end)

            if scope.type is not ScopeType.GLOBAL and scope.value is not None:
                statement = statement.where(SCOPE_COLUMNS[scope.type] == scope.value)

            return Decimal(await session.scalar(statement) or 0)

    @staticmethod
    async def _select(session: AsyncSession, request_id: str) -> RecordedUsage | None:
        row = (
            await session.execute(
                select(UsageRecord).where(UsageRecord.request_id == request_id)
            )
        ).scalar_one_or_none()

        return _from_row(row) if row else None


class InMemoryUsageRepository:
    """For the fast suite, and for asserting on what was recorded without SQL."""

    def __init__(self) -> None:
        self.records: dict[str, RecordedUsage] = {}

    async def record(self, usage: RecordedUsage) -> tuple[RecordedUsage, bool]:
        if usage.request_id in self.records:
            return self.records[usage.request_id], False

        self.records[usage.request_id] = usage

        return usage, True

    async def get(self, request_id: str) -> RecordedUsage | None:
        return self.records.get(request_id)

    async def spend(self, scope: Scope, start: datetime, end: datetime) -> Decimal:
        matching = [
            record
            for record in self.records.values()
            if start <= record.occurred_at < end and _in_scope(record, scope)
        ]

        return sum((r.cost.total for r in matching), Decimal(0))


def _in_scope(record: RecordedUsage, scope: Scope) -> bool:
    if scope.type is ScopeType.GLOBAL or scope.value is None:
        return True

    actual = {
        ScopeType.CALLER: record.caller,
        ScopeType.ENDPOINT: record.endpoint,
        ScopeType.MODEL: record.model,
    }[scope.type]

    return actual == scope.value
