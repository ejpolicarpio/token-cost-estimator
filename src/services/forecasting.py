from typing import Protocol

from src.models.estimation import Forecast, ForecastBasis


class CompletionForecaster(Protocol):
    """Predicts how long an answer will be, or admits it cannot.

    Async and behind a Protocol because the only forecast worth trusting comes
    from recorded history, which phase 4 will put in a database.
    """

    async def forecast(self, model: str, prompt_tokens: int) -> Forecast | None: ...


class NoForecaster:
    """The honest default: no history, no forecast.

    Measured against llama3.2:3b, completion length is not predictable from
    prompt length -- prompts of 26-37 tokens produced answers of 7 to 452
    tokens, a ratio spread of 57x, and one fixed prompt varied 319-512 tokens
    across five runs. A ratio heuristic would be confidently wrong, so this
    returns nothing until there is real history to learn from.
    """

    async def forecast(self, model: str, prompt_tokens: int) -> Forecast | None:
        return None


class FixedForecaster:
    """A constant forecast, for tests and for callers who genuinely know their
    workload better than we do."""

    def __init__(self, tokens: int, detail: str = "fixed") -> None:
        self._tokens = tokens
        self._detail = detail

    async def forecast(self, model: str, prompt_tokens: int) -> Forecast | None:
        return Forecast(
            tokens=self._tokens, basis=ForecastBasis.HISTORY, detail=self._detail
        )
