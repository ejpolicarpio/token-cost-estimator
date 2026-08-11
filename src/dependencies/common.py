from typing import Annotated

from fastapi import Depends, Request

from src.repositories.prices import PriceRepository
from src.services.clock import Clock
from src.services.counting import CounterRegistry


def get_counter_registry(request: Request) -> CounterRegistry:
    """One registry per app, not per request: vocabularies are expensive to
    load and immutable once loaded. A dependency rather than a global so tests
    can swap it."""
    return request.app.counters


def get_price_repository(request: Request) -> PriceRepository:
    return request.app.prices


def get_clock(request: Request) -> Clock:
    return request.app.clock


CounterRegistryDep = Annotated[CounterRegistry, Depends(get_counter_registry)]
PriceRepositoryDep = Annotated[PriceRepository, Depends(get_price_repository)]
ClockDep = Annotated[Clock, Depends(get_clock)]
