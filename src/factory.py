from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.configuration import Settings
from src.endpoints.counting import router as counting_router
from src.endpoints.health import router as health_router
from src.services.counting import (
    CounterRegistry,
    TokenizerUnavailable,
    UnsupportedModel,
    build_registry,
)


class Application(FastAPI):
    settings: Settings
    counters: CounterRegistry


def create_app(
    settings: Settings | None = None, counters: CounterRegistry | None = None
) -> Application:
    _settings = settings or Settings()

    _app = Application(debug=_settings.DEBUG)
    _app.settings = _settings

    _app.counters = counters or build_registry(
        _settings.TOKENIZER_DIR, _settings.TIKTOKEN_CACHE_DIR
    )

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

    # 503 not 4xx: we support the model, this deployment is missing a file.
    @_app.exception_handler(TokenizerUnavailable)
    async def _tokenizer_unavailable(
        _: Request, exc: TokenizerUnavailable
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"error": str(exc)})

    _app.include_router(health_router)
    _app.include_router(counting_router)

    return _app
