from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field

from src.models.money import Money


class GroupBy(StrEnum):
    """The dimensions a spend report can be broken down by.

    Exactly the columns phase 4 made first-class, because those are the
    questions the table was built to answer.
    """

    CALLER = "caller"
    ENDPOINT = "endpoint"
    MODEL = "model"
    PROVIDER = "provider"


class Granularity(StrEnum):
    DAY = "day"
    WEEK = "week"
    MONTH = "month"


class SpendFilter(BaseModel):
    """Narrows a report. Every field is optional and they combine with AND."""

    caller: str | None = None
    endpoint: str | None = None
    model: str | None = None
    provider: str | None = None


class SpendRow(BaseModel):
    key: str
    requests: int
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    total_cost: Money

    @computed_field
    @property
    def cost_per_request(self) -> Money:
        if self.requests == 0:
            return Decimal(0)

        return self.total_cost / self.requests


class SpendReport(BaseModel):
    """Spend broken down one way, over one window.

    `total_cost` is summed from the whole window, not from `rows`, so a
    truncated report still reports the truth about the total.
    """

    group_by: GroupBy
    start: datetime
    end: datetime
    currency: str = "USD"
    rows: list[SpendRow]
    total_cost: Money
    total_requests: int


class TimeBucket(BaseModel):
    period_start: datetime
    requests: int
    prompt_tokens: int
    completion_tokens: int
    total_cost: Money


class SpendSeries(BaseModel):
    granularity: Granularity
    start: datetime
    end: datetime
    currency: str = "USD"
    buckets: list[TimeBucket]

    @computed_field
    @property
    def total_cost(self) -> Money:
        return sum((b.total_cost for b in self.buckets), Decimal(0))


class ReportWindow(BaseModel):
    """A half-open [start, end) window, matching the budget periods."""

    start: datetime
    end: datetime
    limit: int = Field(default=50, ge=1, le=1000)
