from typing import Annotated

from fastapi import Depends, Request

from src.repositories.alerts import AlertRepository
from src.repositories.budgets import BudgetRepository
from src.repositories.prices import PriceRepository
from src.repositories.usage import UsageRepository
from src.services.alerts import AlertService
from src.services.budgets import BudgetService
from src.services.clock import Clock
from src.services.counting import CounterRegistry
from src.services.estimation import EstimationService
from src.services.forecasting import CompletionForecaster
from src.services.recording import RecordingService
from src.services.reporting import ReportingService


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


def get_budget_repository(request: Request) -> BudgetRepository:
    return request.app.budgets


def get_budget_service(request: Request) -> BudgetService:
    return BudgetService(
        budgets=request.app.budgets,
        usage=request.app.usage,
        estimator=get_estimation_service(request),
        clock=request.app.clock,
    )


def get_alert_repository(request: Request) -> AlertRepository:
    return request.app.alerts


def get_alert_service(request: Request) -> AlertService:
    return AlertService(
        budgets=request.app.budgets,
        usage=request.app.usage,
        alerts=request.app.alerts,
        notifier=request.app.notifier,
    )


def get_reporting_service(request: Request) -> ReportingService:
    return ReportingService(usage=request.app.usage)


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
BudgetRepositoryDep = Annotated[BudgetRepository, Depends(get_budget_repository)]
BudgetServiceDep = Annotated[BudgetService, Depends(get_budget_service)]
AlertRepositoryDep = Annotated[AlertRepository, Depends(get_alert_repository)]
AlertServiceDep = Annotated[AlertService, Depends(get_alert_service)]
ReportingServiceDep = Annotated[ReportingService, Depends(get_reporting_service)]
