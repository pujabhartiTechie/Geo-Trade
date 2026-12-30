"""Versioned dashboard response schemas, kept separate from pipeline domain records."""

from datetime import UTC, date
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field

ApiUtcDatetime = Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]
NonEmptyText = Annotated[str, Field(min_length=1)]
UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Number = Annotated[float, Field(allow_inf_nan=False)]


class ApiResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class DataMode(StrEnum):
    CACHE = "CACHE"
    DATABASE = "DATABASE"
    DEMO = "DEMO"


class ServiceState(StrEnum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


class FreshnessMetadata(ApiResponse):
    generated_at: ApiUtcDatetime
    data_as_of: ApiUtcDatetime | None
    stale: bool
    no_data: bool
    data_mode: DataMode


class PaginationMetadata(ApiResponse):
    offset: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=100)]
    total: Annotated[int, Field(ge=0)]
    has_more: bool


class ApiError(ApiResponse):
    code: NonEmptyText
    message: NonEmptyText
    request_id: str | None


class ApiErrorResponse(ApiResponse):
    error: ApiError


class EventArc(ApiResponse):
    source: NonEmptyText
    target: NonEmptyText


class DashboardEvent(ApiResponse):
    event_id: Annotated[int, Field(gt=0)]
    event_type: NonEmptyText
    category: NonEmptyText
    title: NonEmptyText
    summary: str | None
    region: str | None
    country_code: str | None
    occurred_at: ApiUtcDatetime | None
    severity: UnitScore | None
    arc: EventArc | None


class GTIItem(ApiResponse):
    day: date
    scope: NonEmptyText
    region: NonEmptyText
    status: NonEmptyText
    score: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)] | None
    components: dict[str, Number]
    formula_version: NonEmptyText
    calculated_at: ApiUtcDatetime


class PredictionItem(ApiResponse):
    instrument: NonEmptyText
    region: NonEmptyText
    timestamp: ApiUtcDatetime
    horizon: NonEmptyText
    volatility_risk: UnitScore
    bias: NonEmptyText
    risk_regime: NonEmptyText
    confidence: UnitScore
    model_version: NonEmptyText
    feature_version: NonEmptyText


class MarketObservationItem(ApiResponse):
    instrument: NonEmptyText
    timestamp: ApiUtcDatetime
    open: Number | None
    high: Number | None
    low: Number | None
    close: Number
    period_return: Number | None
    volatility: Annotated[Number, Field(ge=0)] | None


class RegionSummary(ApiResponse):
    region: NonEmptyText
    event_count: Annotated[int, Field(ge=0)]
    latest_gti: GTIItem | None


class AssetMapping(ApiResponse):
    instrument: NonEmptyText
    asset_class: str | None
    display_name: str | None


class JobRunSummary(ApiResponse):
    job_name: NonEmptyText
    status: NonEmptyText
    started_at: ApiUtcDatetime | None
    finished_at: ApiUtcDatetime | None
    records_processed: Annotated[int, Field(ge=0)]
    error_count: Annotated[int, Field(ge=0)]


class DashboardSummaryResponse(ApiResponse):
    freshness: FreshnessMetadata
    global_gti: GTIItem | None
    active_events_count: Annotated[int, Field(ge=0)]
    regions_count: Annotated[int, Field(ge=0)]
    top_events: tuple[DashboardEvent, ...]


class EventsResponse(ApiResponse):
    freshness: FreshnessMetadata
    pagination: PaginationMetadata
    items: tuple[DashboardEvent, ...]


class EventDetailResponse(ApiResponse):
    freshness: FreshnessMetadata
    event: DashboardEvent


class RegionsResponse(ApiResponse):
    freshness: FreshnessMetadata
    items: tuple[RegionSummary, ...]


class RegionDetailsResponse(ApiResponse):
    freshness: FreshnessMetadata
    region: NonEmptyText
    assets: tuple[AssetMapping, ...]
    events: tuple[DashboardEvent, ...]
    latest_gti: GTIItem | None
    predictions: tuple[PredictionItem, ...]


class GTIResponse(ApiResponse):
    freshness: FreshnessMetadata
    pagination: PaginationMetadata
    items: tuple[GTIItem, ...]


class MarketPredictionsResponse(ApiResponse):
    freshness: FreshnessMetadata
    pagination: PaginationMetadata
    items: tuple[PredictionItem, ...]


class MarketTimelineResponse(ApiResponse):
    freshness: FreshnessMetadata
    instrument: NonEmptyText
    observations: tuple[MarketObservationItem, ...]
    predictions: tuple[PredictionItem, ...]


class SystemStatusResponse(ApiResponse):
    checked_at: ApiUtcDatetime
    state: ServiceState
    last_successful_run: JobRunSummary | None
    storage_available: bool
