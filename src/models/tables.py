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
