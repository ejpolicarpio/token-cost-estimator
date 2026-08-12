from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Protocol

from sqlalchemy import Select, desc, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.models.budgets import Scope, ScopeType
from src.models.pricing import Cost, TokenUsage
from src.models.recording import RecordedUsage
from src.models.reporting import (
    Granularity,
    GroupBy,
    SpendFilter,
    SpendRow,
    TimeBucket,
)
from src.models.tables import UsageRecord

#: Maps a scope dimension onto the column that carries it.
SCOPE_COLUMNS = {
    ScopeType.CALLER: UsageRecord.caller,
    ScopeType.ENDPOINT: UsageRecord.endpoint,
    ScopeType.MODEL: UsageRecord.model,
}

GROUP_COLUMNS = {
    GroupBy.CALLER: UsageRecord.caller,
    GroupBy.ENDPOINT: UsageRecord.endpoint,
    GroupBy.MODEL: UsageRecord.model,
    GroupBy.PROVIDER: UsageRecord.provider,
}

FILTER_COLUMNS = {
    "caller": UsageRecord.caller,
    "endpoint": UsageRecord.endpoint,
    "model": UsageRecord.model,
    "provider": UsageRecord.provider,
}


def _apply(statement: Select, filters: SpendFilter) -> Select:
    """Filters combine with AND; an unset one is not a filter on empty string."""
    for name, column in FILTER_COLUMNS.items():
        value = getattr(filters, name)

        if value is not None:
            statement = statement.where(column == value)

    return statement


class UsageRepository(Protocol):
    async def record(self, usage: RecordedUsage) -> tuple[RecordedUsage, bool]:
        """Store a record. Returns (stored, created); created is False when
        this request_id was already present."""
        ...

    async def get(self, request_id: str) -> RecordedUsage | None: ...

    async def spend(self, scope: Scope, start: datetime, end: datetime) -> Decimal:
        """Total cost in [start, end) for one scope."""
        ...

    async def spend_by(
        self,
        group_by: GroupBy,
        start: datetime,
        end: datetime,
        filters: SpendFilter,
        limit: int,
    ) -> tuple[list[SpendRow], Decimal, int]:
        """Rows ordered by cost, plus the window's true total and request
        count -- which are not the sum of the rows when `limit` truncates."""
        ...

    async def spend_over_time(
        self,
        granularity: Granularity,
        start: datetime,
        end: datetime,
        filters: SpendFilter,
    ) -> list[TimeBucket]: ...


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

    async def spend_by(
        self,
        group_by: GroupBy,
        start: datetime,
        end: datetime,
        filters: SpendFilter,
        limit: int,
    ) -> tuple[list[SpendRow], Decimal, int]:
        column = GROUP_COLUMNS[group_by]

        async with self._session_factory() as session:
            base = _apply(
                select(UsageRecord).where(
                    UsageRecord.occurred_at >= start, UsageRecord.occurred_at < end
                ),
                filters,
            ).subquery()

            grouped = (
                select(
                    base.c[column.key].label("key"),
                    func.count().label("requests"),
                    func.coalesce(func.sum(base.c.prompt_tokens), 0).label("prompt"),
                    func.coalesce(func.sum(base.c.cached_prompt_tokens), 0).label(
                        "cached"
                    ),
                    func.coalesce(func.sum(base.c.completion_tokens), 0).label(
                        "completion"
                    ),
                    func.coalesce(func.sum(base.c.total_cost), 0).label("cost"),
                )
                .group_by(base.c[column.key])
                # Most expensive first: the point of the report is to find
                # where the money goes. Key breaks ties so paging is stable.
                .order_by(desc("cost"), base.c[column.key])
                .limit(limit)
            )

            rows = [
                SpendRow(
                    key=row.key,
                    requests=row.requests,
                    prompt_tokens=row.prompt,
                    cached_prompt_tokens=row.cached,
                    completion_tokens=row.completion,
                    total_cost=Decimal(row.cost),
                )
                for row in (await session.execute(grouped)).all()
            ]

            # Totals come from the whole window, not from `rows`: a truncated
            # report must still tell the truth about the total.
            totals = (
                await session.execute(
                    select(
                        func.coalesce(func.sum(base.c.total_cost), 0),
                        func.count(),
                    )
                )
            ).one()

            return rows, Decimal(totals[0]), int(totals[1])

    async def spend_over_time(
        self,
        granularity: Granularity,
        start: datetime,
        end: datetime,
        filters: SpendFilter,
    ) -> list[TimeBucket]:
        async with self._session_factory() as session:
            # date_trunc in UTC, matching the budget period windows. Without
            # the AT TIME ZONE the server's timezone would decide where a day
            # begins, and reports would disagree with budgets.
            bucket = func.date_trunc(
                granularity.value, func.timezone("UTC", UsageRecord.occurred_at)
            ).label("bucket")

            statement = (
                _apply(
                    select(
                        bucket,
                        func.count().label("requests"),
                        func.coalesce(func.sum(UsageRecord.prompt_tokens), 0).label(
                            "prompt"
                        ),
                        func.coalesce(func.sum(UsageRecord.completion_tokens), 0).label(
                            "completion"
                        ),
                        func.coalesce(func.sum(UsageRecord.total_cost), 0).label(
                            "cost"
                        ),
                    ).where(
                        UsageRecord.occurred_at >= start, UsageRecord.occurred_at < end
                    ),
                    filters,
                )
                .group_by(bucket)
                .order_by(bucket)
            )

            return [
                TimeBucket(
                    period_start=row.bucket.replace(tzinfo=UTC),
                    requests=row.requests,
                    prompt_tokens=row.prompt,
                    completion_tokens=row.completion,
                    total_cost=Decimal(row.cost),
                )
                for row in (await session.execute(statement)).all()
            ]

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

    def _window(
        self, start: datetime, end: datetime, filters: SpendFilter
    ) -> list[RecordedUsage]:
        return [
            record
            for record in self.records.values()
            if start <= record.occurred_at < end and _matches(record, filters)
        ]

    async def spend_by(
        self,
        group_by: GroupBy,
        start: datetime,
        end: datetime,
        filters: SpendFilter,
        limit: int,
    ) -> tuple[list[SpendRow], Decimal, int]:
        matching = self._window(start, end, filters)
        buckets: dict[str, list[RecordedUsage]] = {}

        for record in matching:
            buckets.setdefault(getattr(record, group_by.value), []).append(record)

        rows = [
            SpendRow(
                key=key,
                requests=len(group),
                prompt_tokens=sum(r.usage.prompt_tokens for r in group),
                cached_prompt_tokens=sum(r.usage.cached_prompt_tokens for r in group),
                completion_tokens=sum(r.usage.completion_tokens for r in group),
                total_cost=sum((r.cost.total for r in group), Decimal(0)),
            )
            for key, group in buckets.items()
        ]
        # Same ordering as the SQL: cost descending, key as the tie-break.
        rows.sort(key=lambda row: (-row.total_cost, row.key))

        total = sum((r.cost.total for r in matching), Decimal(0))

        return rows[:limit], total, len(matching)

    async def spend_over_time(
        self,
        granularity: Granularity,
        start: datetime,
        end: datetime,
        filters: SpendFilter,
    ) -> list[TimeBucket]:
        buckets: dict[datetime, list[RecordedUsage]] = {}

        for record in self._window(start, end, filters):
            buckets.setdefault(_truncate(record.occurred_at, granularity), []).append(
                record
            )

        return [
            TimeBucket(
                period_start=period,
                requests=len(group),
                prompt_tokens=sum(r.usage.prompt_tokens for r in group),
                completion_tokens=sum(r.usage.completion_tokens for r in group),
                total_cost=sum((r.cost.total for r in group), Decimal(0)),
            )
            for period, group in sorted(buckets.items())
        ]


def _truncate(moment: datetime, granularity: Granularity) -> datetime:
    """Mirror Postgres date_trunc in UTC, so both repositories bucket alike."""
    utc = moment.astimezone(UTC)
    midnight = utc.replace(hour=0, minute=0, second=0, microsecond=0)

    if granularity is Granularity.DAY:
        return midnight

    if granularity is Granularity.WEEK:
        # date_trunc('week') starts on Monday, and so does weekday() == 0.
        return midnight - timedelta(days=utc.weekday())

    return midnight.replace(day=1)


def _matches(record: RecordedUsage, filters: SpendFilter) -> bool:
    return all(
        getattr(filters, name) is None
        or getattr(record, name) == getattr(filters, name)
        for name in FILTER_COLUMNS
    )


def _in_scope(record: RecordedUsage, scope: Scope) -> bool:
    if scope.type is ScopeType.GLOBAL or scope.value is None:
        return True

    actual = {
        ScopeType.CALLER: record.caller,
        ScopeType.ENDPOINT: record.endpoint,
        ScopeType.MODEL: record.model,
    }[scope.type]

    return actual == scope.value
