from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, Field, computed_field

from src.models.budgets import Period, Scope
from src.models.money import Money


class Alert(BaseModel):
    """One threshold, crossed once, in one period window.

    The four fields above `threshold_ratio` are the identity of the event, not
    just description: the same threshold crossed again inside the same window
    is the same alert, and crossing it again next month is a different one.
    """

    scope: Scope
    period: Period
    window_start: datetime
    threshold_ratio: Money = Field(gt=0)

    budget_name: str
    limit_amount: Money
    spent: Money
    currency: str = "USD"
    triggered_at: datetime

    @computed_field
    @property
    def threshold_amount(self) -> Money:
        return self.limit_amount * self.threshold_ratio

    @computed_field
    @property
    def breached(self) -> bool:
        """True when the limit itself was crossed, not merely a warning."""
        return self.threshold_ratio >= Decimal(1)

    def summary(self) -> str:
        percent = (self.threshold_ratio * 100).normalize()

        return (
            f"{self.budget_name}: {self.scope} has spent {self.spent} "
            f"{self.currency}, crossing {percent}% of the "
            f"{self.limit_amount} {self.currency} {self.period.value} limit"
        )
