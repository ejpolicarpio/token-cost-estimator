from datetime import date
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, computed_field, model_validator

#: Published prices are quoted per million tokens.
TOKENS_PER_UNIT = Decimal(1_000_000)


def _exact(value: Any) -> Any:
    # A JSON float has already lost precision by the time it reaches us:
    # Decimal(0.1) is 0.1000000000000000055511151231257827. Prices are stored
    # as strings so this never happens, and this refuses the mistake loudly
    # rather than absorbing it.
    if isinstance(value, float):
        raise ValueError(
            f"price {value!r} arrived as a float; store money as a string in JSON"
        )

    return value


ExactDecimal = Annotated[Decimal, BeforeValidator(_exact)]


class ModelPrice(BaseModel):
    """What one model costs per million tokens, from one date onwards."""

    model: str
    provider: str
    currency: str
    effective_from: date
    input: ExactDecimal = Field(ge=0)
    output: ExactDecimal = Field(ge=0)
    # None means the provider offers no cached rate at all, which is not the
    # same as a cached rate of zero.
    cached_input: ExactDecimal | None = Field(default=None, ge=0)
    source: str = ""


class TokenUsage(BaseModel):
    """Tokens to be charged for. Cached prompt tokens are a subset of
    prompt_tokens, not an addition to them."""

    # Examples matter here beyond documentation: without them Swagger's "Try
    # it out" pre-fills zeros, and a zero-token request costs nothing on every
    # model, which reads as though pricing is broken.
    prompt_tokens: int = Field(ge=0, examples=[50000])
    completion_tokens: int = Field(ge=0, examples=[50000])
    cached_prompt_tokens: int = Field(default=0, ge=0, examples=[0])

    @model_validator(mode="after")
    def _cached_is_a_subset(self) -> TokenUsage:
        if self.cached_prompt_tokens > self.prompt_tokens:
            raise ValueError(
                f"cached_prompt_tokens ({self.cached_prompt_tokens}) exceeds "
                f"prompt_tokens ({self.prompt_tokens})"
            )

        return self

    @property
    def uncached_prompt_tokens(self) -> int:
        return self.prompt_tokens - self.cached_prompt_tokens


class Cost(BaseModel):
    """Money, at full precision. Rounding happens at display, never here."""

    # Decimal has no natural JSON example, so without these the generated docs
    # show randomly generated 100-digit numbers.
    currency: str = Field(examples=["USD"])
    input_cost: Decimal = Field(examples=["0.125"])
    cached_input_cost: Decimal = Field(examples=["0.00"])
    output_cost: Decimal = Field(examples=["0.50"])

    @computed_field
    @property
    def total(self) -> Decimal:
        return self.input_cost + self.cached_input_cost + self.output_cost


class PriceRequest(BaseModel):
    """Cost a known token usage. as_of lets you ask what it would have cost on
    a past date, which is the whole point of versioned sheets."""

    model: str = Field(min_length=1, examples=["gpt-4o"])
    usage: TokenUsage
    as_of: date | None = None


class PriceResponse(BaseModel):
    model: str = Field(examples=["gpt-4o"])
    provider: str = Field(examples=["openai"])
    as_of: date
    effective_from: date
    source: str = Field(examples=["https://developers.openai.com/api/docs/pricing"])
    usage: TokenUsage
    cost: Cost
    total_display: Decimal = Field(examples=["0.63"])


class PriceEntry(BaseModel):
    """One row as it appears in a price sheet file."""

    model: str
    effective_from: date
    input: ExactDecimal = Field(ge=0)
    output: ExactDecimal = Field(ge=0)
    cached_input: ExactDecimal | None = Field(default=None, ge=0)


class PriceSheet(BaseModel):
    """One provider's published prices, plus where they came from.

    Provider, currency and source are stated once here rather than repeated on
    every row, and expanded onto each ModelPrice by `to_prices`.
    """

    provider: str
    currency: str
    unit: str
    source: str
    retrieved: date
    note: str = ""
    prices: list[PriceEntry]

    @model_validator(mode="after")
    def _unit_is_the_one_we_price_in(self) -> PriceSheet:
        if self.unit != "per_1m_tokens":
            raise ValueError(
                f"unsupported unit {self.unit!r}; costing assumes per_1m_tokens"
            )

        return self

    def to_prices(self) -> list[ModelPrice]:
        return [
            ModelPrice(
                model=entry.model,
                provider=self.provider,
                currency=self.currency,
                effective_from=entry.effective_from,
                input=entry.input,
                output=entry.output,
                cached_input=entry.cached_input,
                source=self.source,
            )
            for entry in self.prices
        ]
