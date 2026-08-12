from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field

from src.models.counting import Message
from src.models.estimation import Estimate
from src.models.money import Money


class Period(StrEnum):
    """Budget windows, all anchored to UTC.

    A period that shifted with the caller's timezone would make the same spend
    land in different months depending on who asked.
    """

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class Enforcement(StrEnum):
    SOFT = "soft"
    HARD = "hard"


class ScopeType(StrEnum):
    GLOBAL = "global"
    CALLER = "caller"
    ENDPOINT = "endpoint"
    MODEL = "model"


class Scope(BaseModel):
    type: ScopeType
    value: str | None = None

    def matches_column(self) -> str | None:
        return None if self.type is ScopeType.GLOBAL else self.type.value

    def __str__(self) -> str:
        return (
            self.type.value if self.value is None else f"{self.type.value}={self.value}"
        )


class Budget(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    scope: Scope
    period: Period
    limit_amount: Money = Field(gt=0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    enforcement: Enforcement = Enforcement.SOFT
    #: Fraction of the limit at which to start warning.
    warn_at_ratio: Money = Field(default=Decimal("0.8"), gt=0, le=1)


class Outcome(StrEnum):
    ALLOW = "allow"
    WARN = "warn"
    DENY = "deny"
    #: A hard limit that cannot be guaranteed, because the request has no
    #: ceiling to check against.
    INDETERMINATE = "indeterminate"


class BudgetVerdict(BaseModel):
    """One budget's answer about one request."""

    budget: Budget
    window_start: datetime
    window_end: datetime
    spent: Money
    #: What this request could add. None when the request is uncapped.
    projected: Money | None
    outcome: Outcome
    reason: str

    @computed_field
    @property
    def remaining(self) -> Money:
        return self.budget.limit_amount - self.spent

    @computed_field
    @property
    def used_ratio(self) -> Money:
        return self.spent / self.budget.limit_amount


class BudgetDecision(BaseModel):
    """The combined answer. The most restrictive verdict wins -- a request
    allowed by one budget and denied by another is denied."""

    outcome: Outcome
    estimate: Estimate
    verdicts: list[BudgetVerdict]

    @computed_field
    @property
    def allowed(self) -> bool:
        return self.outcome in (Outcome.ALLOW, Outcome.WARN)


class BudgetCheckRequest(BaseModel):
    caller: str = Field(min_length=1, max_length=255, examples=["acme-corp"])
    endpoint: str = Field(min_length=1, max_length=255, examples=["/v1/summarise"])
    model: str = Field(min_length=1, examples=["gpt-4o"])
    messages: list[Message] = Field(
        min_length=1,
        examples=[[{"role": "user", "content": "Explain what a hash map is."}]],
    )
    max_tokens: int | None = Field(default=None, ge=1, examples=[512])
    expected_completion_tokens: int | None = Field(default=None, ge=0)
