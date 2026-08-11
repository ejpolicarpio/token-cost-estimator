from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field

from src.models.counting import Message, TokenCount


class ForecastBasis(StrEnum):
    """Where an expected-completion number came from.

    Reported on every estimate for the same reason a price carries its source
    URL: a number nobody can trace is a number nobody should trust.
    """

    NONE = "none"
    CALLER_HINT = "caller_hint"
    HISTORY = "history"


class Forecast(BaseModel):
    tokens: int = Field(ge=0)
    basis: ForecastBasis
    detail: str = ""


class PromptEstimate(BaseModel):
    """The knowable half. Exact count, exact price, exact cost."""

    tokens: TokenCount
    cost: Decimal


class CompletionEstimate(BaseModel):
    """The unknowable half.

    `max_*` is a true ceiling and only exists when the caller set max_tokens --
    without one, the provider applies its own default cap, which we do not
    know, so nothing here can honestly be called an upper bound.

    `expected_*` is a forecast and may be wrong in either direction.
    """

    max_tokens: int | None = None
    max_cost: Decimal | None = None
    expected_tokens: int | None = None
    expected_cost: Decimal | None = None
    basis: ForecastBasis = ForecastBasis.NONE
    detail: str = ""

    @computed_field
    @property
    def bounded(self) -> bool:
        return self.max_cost is not None


class Estimate(BaseModel):
    model: str
    provider: str
    currency: str
    as_of: date
    effective_from: date
    source: str
    prompt: PromptEstimate
    completion: CompletionEstimate

    @computed_field
    @property
    def max_total(self) -> Decimal | None:
        """Most this request can cost. None when the caller set no ceiling."""
        if self.completion.max_cost is None:
            return None

        return self.prompt.cost + self.completion.max_cost

    @computed_field
    @property
    def expected_total(self) -> Decimal | None:
        if self.completion.expected_cost is None:
            return None

        return self.prompt.cost + self.completion.expected_cost

    @computed_field
    @property
    def floor_total(self) -> Decimal:
        """What the request costs even if the model returns nothing.

        Always known, always charged. For short prompts this is mostly chat
        template overhead.
        """
        return self.prompt.cost


class EstimateRequest(BaseModel):
    model: str = Field(min_length=1, examples=["gpt-4o"])
    messages: list[Message] = Field(
        min_length=1,
        examples=[[{"role": "user", "content": "Explain what a hash map is."}]],
    )
    max_tokens: int | None = Field(default=None, ge=1, examples=[512])
    expected_completion_tokens: int | None = Field(default=None, ge=0, examples=[None])
    as_of: date | None = None
