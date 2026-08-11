from typing import Annotated

from fastapi import Depends, Request

from src.repositories.prices import PriceRepository
from src.repositories.usage import UsageRepository
from src.services.clock import Clock
from src.services.counting import CounterRegistry
from src.services.estimation import EstimationService
from src.services.forecasting import CompletionForecaster
from src.services.recording import RecordingService


def get_counter_registry(request: Request) -> CounterRegistry:
    """One registry per app, not per request: vocabularies are expensive to
    load and immutable once loaded. A dependency rather than a global so tests
    can swap it."""
    return request.app.counters


def get_price_repository(request: Request) -> PriceRepository:
    return request.app.prices


def get_clock(request: Request) -> Clock:
    return request.app.clock


def get_forecaster(request: Request) -> CompletionForecaster:
    return request.app.forecaster


def get_usage_repository(request: Request) -> UsageRepository:
    return request.app.usage


def get_recording_service(request: Request) -> RecordingService:
    return RecordingService(prices=request.app.prices, usage=request.app.usage)


def get_estimation_service(request: Request) -> EstimationService:
    """Built per request, but out of objects the app already owns, so this
    costs nothing beyond binding four references together."""
    return EstimationService(
        counters=request.app.counters,
        prices=request.app.prices,
        forecaster=request.app.forecaster,
        clock=request.app.clock,
    )


CounterRegistryDep = Annotated[CounterRegistry, Depends(get_counter_registry)]
PriceRepositoryDep = Annotated[PriceRepository, Depends(get_price_repository)]
ClockDep = Annotated[Clock, Depends(get_clock)]
ForecasterDep = Annotated[CompletionForecaster, Depends(get_forecaster)]
EstimationServiceDep = Annotated[EstimationService, Depends(get_estimation_service)]
UsageRepositoryDep = Annotated[UsageRepository, Depends(get_usage_repository)]
RecordingServiceDep = Annotated[RecordingService, Depends(get_recording_service)]
