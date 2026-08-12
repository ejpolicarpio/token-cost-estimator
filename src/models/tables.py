from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import BaseModel

#: Costs go far below a cent -- 26 tokens of gpt-4o is $0.000065 -- so the
#: scale is generous. Rounding at the storage layer would reintroduce exactly
#: the error the Decimal arithmetic exists to avoid.
MONEY = Numeric(20, 12)
#: Rates are published per million tokens: $0.005 to $600.00.
RATE = Numeric(12, 6)


class UsageRecord(BaseModel):
    """What one request actually cost. Table name: usage_record."""

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)

    # Unique because a retried record must not be counted twice. Recording is
    # the one place double-counting is silent: the number just grows.
    request_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)

    # Attribution. These are the columns the whole table exists for -- you can
    # add a column later, but you cannot backfill who made a request that was
    # recorded without saying.
    endpoint: Mapped[str] = mapped_column(String(255))
    caller: Mapped[str] = mapped_column(String(255))
    model: Mapped[str] = mapped_column(String(255))
    provider: Mapped[str] = mapped_column(String(64))

    # When the request happened, not when we wrote the row. Prices are looked
    # up against this, and a delayed write must not be priced at today's rate.
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    status_code: Mapped[int] = mapped_column(Integer)

    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cached_prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)

    # The rates actually applied, copied onto the row. An invoice line that
    # cannot be checked without another table is not an invoice line: this
    # makes the arithmetic verifiable from the row alone, and detectable if a
    # price sheet is edited after the fact.
    currency: Mapped[str] = mapped_column(String(3))
    input_rate: Mapped[Decimal] = mapped_column(RATE)
    cached_input_rate: Mapped[Decimal | None] = mapped_column(RATE, default=None)
    output_rate: Mapped[Decimal] = mapped_column(RATE)
    price_effective_from: Mapped[date] = mapped_column(Date)

    input_cost: Mapped[Decimal] = mapped_column(MONEY)
    cached_input_cost: Mapped[Decimal] = mapped_column(MONEY)
    output_cost: Mapped[Decimal] = mapped_column(MONEY)
    total_cost: Mapped[Decimal] = mapped_column(MONEY)

    __table_args__ = (
        # The two questions this table is asked: what has this caller spent,
        # and what has this endpoint cost. Composite rather than separate
        # single-column indexes, since Postgres can use a composite index for
        # queries on its leading column.
        Index("ix_usage_record_caller_occurred_at", "caller", "occurred_at"),
        Index("ix_usage_record_endpoint_occurred_at", "endpoint", "occurred_at"),
        # Feeds the phase 3 forecaster: completion length by model over time.
        Index("ix_usage_record_model_occurred_at", "model", "occurred_at"),
    )


class Budget(BaseModel):
    """A spending limit for one scope over one period. Table name: budget."""

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255))

    # Stored as values rather than database enums: adding a period or scope
    # later then needs no ALTER TYPE, which is a migration that locks the table.
    scope_type: Mapped[str] = mapped_column(String(16))
    # NULL means the budget applies to each value of that dimension
    # individually -- one $100 limit per caller, not $100 shared between them.
    scope_value: Mapped[str | None] = mapped_column(String(255), default=None)
    period: Mapped[str] = mapped_column(String(16))
    enforcement: Mapped[str] = mapped_column(String(8))

    limit_amount: Mapped[Decimal] = mapped_column(MONEY)
    currency: Mapped[str] = mapped_column(String(3), default="USD")
    warn_at_ratio: Mapped[Decimal] = mapped_column(
        Numeric(4, 3), default=Decimal("0.8")
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        # One budget per scope and period, so a request cannot be judged twice
        # by two limits that disagree about the same thing.
        #
        # NULLS NOT DISTINCT because scope_value is NULL for the common case --
        # "one limit per caller" -- and Postgres treats NULLs as distinct by
        # default, which would let two such budgets coexist and quietly judge
        # every request twice. Needs Postgres 15+.
        UniqueConstraint(
            "scope_type",
            "scope_value",
            "period",
            name="uq_budget_scope_period",
            postgresql_nulls_not_distinct=True,
        ),
        Index("ix_budget_scope_type_scope_value", "scope_type", "scope_value"),
    )


class Alert(BaseModel):
    """A threshold crossing that has already been notified. Table name: alert.

    Rows here exist to answer one question: have we already told someone about
    this? The unique constraint is the whole mechanism -- without it, a naive
    "spend > threshold" check fires on every request after the crossing.
    """

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)

    scope_type: Mapped[str] = mapped_column(String(16))
    scope_value: Mapped[str | None] = mapped_column(String(255), default=None)
    period: Mapped[str] = mapped_column(String(16))
    # The window this crossing belongs to. Crossing 80% again next month is a
    # new event, not a duplicate, and this column is what distinguishes them.
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    threshold_ratio: Mapped[Decimal] = mapped_column(Numeric(4, 3))

    budget_name: Mapped[str] = mapped_column(String(255))
    limit_amount: Mapped[Decimal] = mapped_column(MONEY)
    spent: Mapped[Decimal] = mapped_column(MONEY)
    currency: Mapped[str] = mapped_column(String(3), default="USD")

    triggered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )

    __table_args__ = (
        # The idempotency key. NULLS NOT DISTINCT for the same reason as
        # budget: scope_value is NULL for per-dimension budgets, and Postgres
        # would otherwise treat every crossing as a fresh row.
        UniqueConstraint(
            "scope_type",
            "scope_value",
            "period",
            "window_start",
            "threshold_ratio",
            name="uq_alert_scope_window_threshold",
            postgresql_nulls_not_distinct=True,
        ),
    )
