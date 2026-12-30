"""FastAPI application factory and read-only versioned dashboard routes."""

import logging
from datetime import datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.orm import sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException

from geotrade.api_contracts import (
    ApiError,
    ApiErrorResponse,
    DashboardSummaryResponse,
    EventDetailResponse,
    EventsResponse,
    GTIResponse,
    MarketPredictionsResponse,
    MarketTimelineResponse,
    RegionDetailsResponse,
    RegionsResponse,
    SystemStatusResponse,
)
from geotrade.cache import DashboardCache, DisabledDashboardCache
from geotrade.config import Settings
from geotrade.db.engine import make_engine
from geotrade.db.repositories import SqlAlchemyStore
from geotrade.errors import GeoTradeError
from geotrade.repositories import DashboardReadRepository
from geotrade.services.dashboard import DashboardService

logger = logging.getLogger(__name__)
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ApiErrorResponse, "description": "Invalid parameter"},
    404: {"model": ApiErrorResponse, "description": "Record not found"},
    503: {"model": ApiErrorResponse, "description": "Storage unavailable"},
    500: {"model": ApiErrorResponse, "description": "Unexpected error"},
}


def create_app(
    settings: Settings | None = None,
    repository: DashboardReadRepository | None = None,
    cache: DashboardCache | None = None,
) -> FastAPI:
    settings = settings or Settings()
    engine = None
    if repository is None:
        engine = make_engine(settings.database_url)
        repository = SqlAlchemyStore(sessionmaker(engine, expire_on_commit=False))
    cache = cache or DisabledDashboardCache()
    service = DashboardService(repository, cache, settings)

    app = FastAPI(
        title="GeoTrade Dashboard API",
        version="1.0.0",
        description="Read-only dashboard contract; routes do not trigger ingestion or inference.",
    )
    app.state.dashboard_service = service
    app.state.engine = engine

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request.state.request_id = str(uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(GeoTradeError)
    async def geotrade_error_handler(request: Request, exc: GeoTradeError) -> JSONResponse:
        payload = ApiErrorResponse(
            error=ApiError(
                code=exc.code,
                message=exc.message,
                request_id=getattr(request.state, "request_id", None),
            )
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        payload = ApiErrorResponse(
            error=ApiError(
                code="INVALID_PARAMETER",
                message="The request parameters are invalid.",
                request_id=getattr(request.state, "request_id", None),
            )
        )
        return JSONResponse(status_code=400, content=payload.model_dump(mode="json"))

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else "INVALID_PARAMETER"
        message = (
            "The requested record was not found."
            if exc.status_code == 404
            else "The request could not be completed."
        )
        payload = ApiErrorResponse(
            error=ApiError(
                code=code,
                message=message,
                request_id=getattr(request.state, "request_id", None),
            )
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump(mode="json"))

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled API error request_id=%s", request_id, exc_info=exc)
        payload = ApiErrorResponse(
            error=ApiError(
                code="INTERNAL_ERROR",
                message="An unexpected error occurred.",
                request_id=request_id,
            )
        )
        return JSONResponse(status_code=500, content=payload.model_dump(mode="json"))

    router = APIRouter()

    @router.get(
        "/api/v1/dashboard/summary",
        response_model=DashboardSummaryResponse,
        responses=ERROR_RESPONSES,
    )
    def dashboard_summary(request: Request) -> DashboardSummaryResponse:
        return _service(request).summary()

    @router.get(
        "/api/v1/dashboard/events",
        response_model=EventsResponse,
        description=(
            "category is the stored event_type. Arc endpoints are not inferred; "
            "arc is null when they are not stored."
        ),
        responses=ERROR_RESPONSES,
    )
    def dashboard_events(
        request: Request,
        region: Annotated[str | None, Query(min_length=1)] = None,
        category: Annotated[str | None, Query(min_length=1)] = None,
        from_time: Annotated[datetime | None, Query(alias="from")] = None,
        to_time: Annotated[datetime | None, Query(alias="to")] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> EventsResponse:
        return _service(request).events(region, category, from_time, to_time, limit, offset)

    @router.get(
        "/api/v1/dashboard/events/{event_id}",
        response_model=EventDetailResponse,
        responses=ERROR_RESPONSES,
    )
    def dashboard_event(
        request: Request, event_id: Annotated[int, Path(gt=0)]
    ) -> EventDetailResponse:
        return _service(request).event(event_id)

    @router.get(
        "/api/v1/dashboard/regions",
        response_model=RegionsResponse,
        responses=ERROR_RESPONSES,
    )
    def dashboard_regions(request: Request) -> RegionsResponse:
        return _service(request).regions()

    @router.get(
        "/api/v1/dashboard/regions/{region}/details",
        response_model=RegionDetailsResponse,
        responses=ERROR_RESPONSES,
    )
    def region_details(
        request: Request, region: Annotated[str, Path(min_length=1)]
    ) -> RegionDetailsResponse:
        return _service(request).region_details(region)

    @router.get(
        "/api/v1/dashboard/gti",
        response_model=GTIResponse,
        responses=ERROR_RESPONSES,
    )
    def dashboard_gti(
        request: Request,
        region: Annotated[str | None, Query(min_length=1)] = None,
        from_time: Annotated[datetime | None, Query(alias="from")] = None,
        to_time: Annotated[datetime | None, Query(alias="to")] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> GTIResponse:
        return _service(request).gti(region, from_time, to_time, limit, offset)

    @router.get(
        "/api/v1/market/predictions",
        response_model=MarketPredictionsResponse,
        responses=ERROR_RESPONSES,
    )
    def market_predictions(
        request: Request,
        instrument: Annotated[str | None, Query(min_length=1)] = None,
        region: Annotated[str | None, Query(min_length=1)] = None,
        horizon: Annotated[str | None, Query(min_length=1)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> MarketPredictionsResponse:
        return _service(request).predictions(instrument, region, horizon, limit, offset)

    @router.get(
        "/api/v1/market/timeline",
        response_model=MarketTimelineResponse,
        responses=ERROR_RESPONSES,
    )
    def market_timeline(
        request: Request,
        instrument: Annotated[str, Query(min_length=1)],
        from_time: Annotated[datetime, Query(alias="from")],
        to_time: Annotated[datetime, Query(alias="to")],
    ) -> MarketTimelineResponse:
        return _service(request).timeline(instrument, from_time, to_time)

    @router.get(
        "/api/v1/system/status",
        response_model=SystemStatusResponse,
        responses=ERROR_RESPONSES,
    )
    def system_status(request: Request) -> SystemStatusResponse:
        return _service(request).system_status()

    app.include_router(router)
    return app


def _service(request: Request) -> DashboardService:
    return request.app.state.dashboard_service


app = create_app()
