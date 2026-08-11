from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from src.models.counting import Message, TokenCount
from src.models.estimation import (
    CompletionEstimate,
    Estimate,
    Forecast,
    ForecastBasis,
    PromptEstimate,
)
from src.models.pricing import ModelPrice, TokenUsage
from src.repositories.prices import PriceRepository
from src.services.clock import Clock
from src.services.counting import CounterRegistry
from src.services.forecasting import CompletionForecaster
from src.services.pricing import cost_of

NO_FORECAST = (
    "no history recorded; completion length is not predictable from prompt length"
)


def estimate(
    count: TokenCount,
    price: ModelPrice,
    as_of: date,
    max_tokens: int | None = None,
    forecast: Forecast | None = None,
) -> Estimate:
    """Turn a counted prompt and a price into an estimate. Pure.

    The prompt half is exact: the tokens are counted, the price is recorded,
    and multiplying them involves no guessing. The completion half cannot be,
    so it is reported as a ceiling and a forecast rather than as one number
    that hides which of the two it is.

    `as_of` is passed in rather than read from a clock, which is what keeps
    this a function of its arguments.
    """
    prompt_cost = cost_of(
        TokenUsage(prompt_tokens=count.total, completion_tokens=0), price
    ).total

    completion = CompletionEstimate(
        max_tokens=max_tokens,
        max_cost=_completion_cost(max_tokens, price),
        expected_tokens=forecast.tokens if forecast else None,
        expected_cost=_completion_cost(forecast.tokens if forecast else None, price),
        basis=forecast.basis if forecast else ForecastBasis.NONE,
        detail=forecast.detail if forecast else NO_FORECAST,
    )

    return Estimate(
        model=price.model,
        provider=price.provider,
        currency=price.currency,
        as_of=as_of,
        effective_from=price.effective_from,
        source=price.source,
        prompt=PromptEstimate(tokens=count, cost=prompt_cost),
        completion=completion,
    )


def _completion_cost(tokens: int | None, price: ModelPrice) -> Decimal | None:
    if tokens is None:
        return None

    return cost_of(TokenUsage(prompt_tokens=0, completion_tokens=tokens), price).total


class EstimationService:
    """Wires counting, pricing and forecasting together.

    Everything impure lives here -- the clock, the price lookup, the forecast
    query -- so that `estimate` above stays a function of its arguments.
    """

    def __init__(
        self,
        counters: CounterRegistry,
        prices: PriceRepository,
        forecaster: CompletionForecaster,
        clock: Clock,
    ) -> None:
        self._counters = counters
        self._prices = prices
        self._forecaster = forecaster
        self._clock = clock

    async def estimate(
        self,
        model: str,
        messages: Sequence[Message],
        max_tokens: int | None = None,
        expected_completion_tokens: int | None = None,
        as_of: date | None = None,
    ) -> Estimate:
        at = as_of or self._clock.today()

        count = self._counters.for_model(model).count_messages(messages)
        price = await self._prices.price_for(model, at)
        forecast = await self._resolve_forecast(
            model, count.total, expected_completion_tokens
        )

        return estimate(count, price, at, max_tokens, forecast)

    async def _resolve_forecast(
        self, model: str, prompt_tokens: int, hint: int | None
    ) -> Forecast | None:
        # A caller who states their own expectation outranks ours: they know
        # their workload, and the basis records that it was their number.
        if hint is not None:
            return Forecast(
                tokens=hint,
                basis=ForecastBasis.CALLER_HINT,
                detail="supplied by the caller",
            )

        return await self._forecaster.forecast(model, prompt_tokens)
