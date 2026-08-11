from datetime import date
from typing import Protocol


class Clock(Protocol):
    def today(self) -> date: ...


class SystemClock:
    def today(self) -> date:
        return date.today()


class FrozenClock:
    """A fixed date, so a test asserting on historical prices does not start
    failing when the calendar moves."""

    def __init__(self, day: date) -> None:
        self._day = day

    def today(self) -> date:
        return self._day
