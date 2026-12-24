from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.base import RequestResponseEndpoint

from .api.dependencies import Resources
from .api.routes import router
from .api.schemas import Error
from .config import Settings
from .db import make_engine
from .inference import RadiographClassifier


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        classifier = RadiographClassifier(config.weights_path)
        engine = make_engine(config.database_url)
        try:
            app.state.resources = Resources(config, engine, classifier)
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="Chest X-ray Classification",
        description=(
            "Upload a PNG or JPEG with **POST /forward**. To access prediction history, "
            "select **Authorize** and enter `ADMIN_USERNAME` and `ADMIN_PASSWORD` from `.env`. "
            "This model is for educational use only."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def start_timer(request: Request, call_next: RequestResponseEndpoint) -> Response:
        request.state.started_at = perf_counter()
        return await call_next(request)

    @app.exception_handler(SQLAlchemyError)
    async def database_unavailable(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        error = Error(detail="Database unavailable. Check the connection and database schema.")
        return JSONResponse(status_code=503, content=error.model_dump())

    app.include_router(router)
    return app
