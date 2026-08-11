from decimal import ROUND_HALF_UP, Decimal

from src.models.pricing import TOKENS_PER_UNIT, Cost, ModelPrice, TokenUsage

#: Display precisions. Money is never rounded during arithmetic, only on the
#: way out, so these are presentation choices rather than accounting ones.
CENTS = Decimal("0.01")
MICROS = Decimal("0.000001")


class PricingError(Exception):
    pass


class UnknownModelPrice(PricingError):
    """No price sheet entry for this model. Fatal, like an unknown tokenizer:
    treating it as free would report every request as costing nothing."""

    def __init__(self, model: str) -> None:
        super().__init__(f"No price for model {model!r}.")
        self.model = model


class PriceNotYetEffective(PricingError):
    """The model is priced, but not as far back as the date asked about."""

    def __init__(self, model: str, asked: object, earliest: object) -> None:
        super().__init__(
            f"No price for {model!r} on {asked}; earliest recorded is {earliest}."
        )
        self.model = model


class CachedRateUnavailable(PricingError):
    """Cached tokens were reported for a model that has no cached rate."""

    def __init__(self, model: str) -> None:
        super().__init__(f"Model {model!r} has no cached input rate.")
        self.model = model


def cost_of(usage: TokenUsage, price: ModelPrice) -> Cost:
    """Tokens plus a price equals money. No clock, no IO, no rounding.

    Every division here is by a power of ten, so the result is exact and there
    is nothing to round. Rounding to the cent per request would report almost
    every individual request as costing zero.
    """
    if usage.cached_prompt_tokens and price.cached_input is None:
        raise CachedRateUnavailable(price.model)

    cached_rate = price.cached_input or Decimal(0)

    return Cost(
        currency=price.currency,
        input_cost=_charge(usage.uncached_prompt_tokens, price.input),
        cached_input_cost=_charge(usage.cached_prompt_tokens, cached_rate),
        output_cost=_charge(usage.completion_tokens, price.output),
    )


def _charge(tokens: int, per_million: Decimal) -> Decimal:
    return (Decimal(tokens) * per_million) / TOKENS_PER_UNIT


def to_display(amount: Decimal, precision: Decimal = CENTS) -> Decimal:
    """Round for presentation. ROUND_HALF_UP because bankers' rounding
    surprises people reading an invoice."""
    return amount.quantize(precision, rounding=ROUND_HALF_UP)
