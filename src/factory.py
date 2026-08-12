from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncEngine

from src.configuration import Settings
from src.databases.session import create_database_engine, create_session_factory
from src.endpoints.alerts import router as alerts_router
from src.endpoints.budgets import router as budgets_router
from src.endpoints.counting import router as counting_router
from src.endpoints.estimation import router as estimation_router
from src.endpoints.health import router as health_router
from src.endpoints.pricing import router as pricing_router
from src.endpoints.recording import router as recording_router
from src.endpoints.reporting import router as reporting_router
from src.repositories.alerts import AlertRepository, PostgresAlertRepository
from src.repositories.budgets import (
    BudgetRepository,
    PostgresBudgetRepository,
)
from src.repositories.prices import InMemoryPriceRepository, PriceRepository
from src.repositories.usage import PostgresUsageRepository, UsageRepository
from src.services.clock import Clock, SystemClock
from src.services.counting import (
    CounterRegistry,
    TokenizerUnavailable,
    UnsupportedModel,
    build_registry,
)
from src.services.forecasting import CompletionForecaster, NoForecaster
from src.services.notifications import LoggingNotifier, Notifier
from src.services.pricing import (
    CachedRateUnavailable,
    PriceNotYetEffective,
    UnknownModelPrice,
)


class Application(FastAPI):
    settings: Settings
    counters: CounterRegistry
    prices: PriceRepository
    clock: Clock
    forecaster: CompletionForecaster
    usage: UsageRepository
    budgets: BudgetRepository
    alerts: AlertRepository
    notifier: Notifier
    engine: AsyncEngine | None


def create_app(
    settings: Settings | None = None,
    counters: CounterRegistry | None = None,
    prices: PriceRepository | None = None,
    clock: Clock | None = None,
    forecaster: CompletionForecaster | None = None,
    usage: UsageRepository | None = None,
    budgets: BudgetRepository | None = None,
    alerts: AlertRepository | None = None,
    notifier: Notifier | None = None,
) -> Application:
    _settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: Application) -> AsyncIterator[None]:
        yield

        if app.engine is not None:
            await app.engine.dispose()

    _app = Application(debug=_settings.DEBUG, lifespan=lifespan)
    _app.settings = _settings

    _app.counters = counters or build_registry(
        _settings.TOKENIZER_DIR, _settings.TIKTOKEN_CACHE_DIR
    )
    _app.prices = prices or InMemoryPriceRepository.from_directory(_settings.PRICE_DIR)
    _app.clock = clock or SystemClock()
    _app.forecaster = forecaster or NoForecaster()

    # create_async_engine does not connect, it only builds a pool, so an app
    # whose usage repository is injected never touches Postgres at all -- which
    # is what lets the fast suite run without a database.
    _app.engine = None

    _app.notifier = notifier or LoggingNotifier()

    if usage is not None and budgets is not None and alerts is not None:
        _app.usage = usage
        _app.budgets = budgets
        _app.alerts = alerts
    else:
        _app.engine = create_database_engine(_settings)
        sessions = create_session_factory(_app.engine)
        _app.usage = usage or PostgresUsageRepository(sessions)
        _app.budgets = budgets or PostgresBudgetRepository(sessions)
        _app.alerts = alerts or PostgresAlertRepository(sessions)

    _app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 422 not 404: the model is a field of a request we understood.
    @_app.exception_handler(UnsupportedModel)
    async def _unsupported_model(_: Request, exc: UnsupportedModel) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": str(exc), "model": exc.model},
        )

    @_app.exception_handler(UnknownModelPrice)
    async def _unknown_price(_: Request, exc: UnknownModelPrice) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": str(exc), "model": exc.model},
        )

    @_app.exception_handler(PriceNotYetEffective)
    async def _not_yet_effective(_: Request, exc: PriceNotYetEffective) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": str(exc), "model": exc.model},
        )

    @_app.exception_handler(CachedRateUnavailable)
    async def _no_cached_rate(_: Request, exc: CachedRateUnavailable) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": str(exc), "model": exc.model},
        )

    # 503 not 4xx: we support the model, this deployment is missing a file.
    @_app.exception_handler(TokenizerUnavailable)
    async def _tokenizer_unavailable(
        _: Request, exc: TokenizerUnavailable
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"error": str(exc)})

    _app.include_router(health_router)
    _app.include_router(counting_router)
    _app.include_router(pricing_router)
    _app.include_router(estimation_router)
    _app.include_router(recording_router)
    _app.include_router(budgets_router)
    _app.include_router(alerts_router)
    _app.include_router(reporting_router)

    return _app
