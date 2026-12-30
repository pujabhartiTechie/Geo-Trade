import json
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from geotrade import api_contracts
from geotrade.api_contracts import (
    ApiError,
    AssetMapping,
    DashboardEvent,
    DashboardSummaryResponse,
    EventArc,
    EventDetailResponse,
    EventsResponse,
    FreshnessMetadata,
    GTIItem,
    GTIResponse,
    JobRunSummary,
    MarketObservationItem,
    MarketPredictionsResponse,
    MarketTimelineResponse,
    PaginationMetadata,
    PredictionItem,
    RegionDetailsResponse,
    RegionsResponse,
    RegionSummary,
    SystemStatusResponse,
)
from geotrade.domain import (
    ClusterAssignment,
    FeatureVector,
    GTIRecord,
    JobRun,
    MarketObservation,
    NarrativeCluster,
    NormalizedArticle,
    Prediction,
    RawArticle,
    StageResult,
)

OPENAPI_PATH = Path(__file__).parents[1] / "contracts" / "openapi-v1.json"
OPENAPI = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))

RESPONSE_MODELS = {
    "ApiError": ApiError,
    "AssetMapping": AssetMapping,
    "DashboardEvent": DashboardEvent,
    "DashboardSummaryResponse": DashboardSummaryResponse,
    "EventArc": EventArc,
    "EventsResponse": EventsResponse,
    "EventDetailResponse": EventDetailResponse,
    "FreshnessMetadata": FreshnessMetadata,
    "RegionsResponse": RegionsResponse,
    "GTIItem": GTIItem,
    "RegionDetailsResponse": RegionDetailsResponse,
    "GTIResponse": GTIResponse,
    "JobRunSummary": JobRunSummary,
    "MarketObservationItem": MarketObservationItem,
    "MarketPredictionsResponse": MarketPredictionsResponse,
    "MarketTimelineResponse": MarketTimelineResponse,
    "PaginationMetadata": PaginationMetadata,
    "PredictionItem": PredictionItem,
    "RegionSummary": RegionSummary,
    "SystemStatusResponse": SystemStatusResponse,
}


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (
            RawArticle,
            {"source": "demo", "fetched_at": datetime(2026, 1, 1), "url": "https://example.test/a"},
        ),
        (
            NormalizedArticle,
            {
                "title": "Title",
                "source": "demo",
                "source_weight": 0.5,
                "published_at": datetime(2026, 1, 1),
                "url": "https://example.test/a",
                "language": "en",
                "content_hash": "hash",
            },
        ),
        (
            MarketObservation,
            {"instrument": "DEMO", "timestamp": datetime(2026, 1, 1), "close": 1},
        ),
        (
            GTIRecord,
            {
                "day": date(2026, 1, 1),
                "scope": "GLOBAL",
                "region": "GLOBAL",
                "status": "NO_DATA",
                "score": None,
                "formula_version": "test",
                "calculated_at": datetime(2026, 1, 1),
            },
        ),
        (
            JobRun,
            {"job_name": "test", "status": "RUNNING", "started_at": datetime(2026, 1, 1)},
        ),
        (
            ClusterAssignment,
            {"article_id": 1, "cluster_id": "cluster", "assigned_at": datetime(2026, 1, 1)},
        ),
        (
            NarrativeCluster,
            {
                "cluster_id": "cluster",
                "title": "Title",
                "created_at": datetime(2026, 1, 1),
                "updated_at": datetime(2026, 1, 1),
                "article_count": 0,
            },
        ),
        (
            FeatureVector,
            {
                "instrument": "DEMO",
                "region": "DEMO",
                "computed_at": datetime(2026, 1, 1),
                "feature_version": "test",
                "values": {},
            },
        ),
        (
            Prediction,
            {
                "instrument": "DEMO",
                "region": "DEMO",
                "timestamp": datetime(2026, 1, 1),
                "horizon": "configured",
                "volatility_risk": 0.5,
                "bias": "NEUTRAL",
                "risk_regime": "MEDIUM",
                "confidence": 0.5,
                "model_version": "test",
                "feature_version": "test",
            },
        ),
        (
            StageResult,
            {
                "stage_name": "test",
                "status": "SUCCEEDED",
                "started_at": datetime(2026, 1, 1),
                "finished_at": datetime(2026, 1, 1),
            },
        ),
    ],
)
def test_domain_records_reject_naive_datetimes(model, fields):
    with pytest.raises(ValidationError):
        model(**fields)


def test_domain_timestamps_normalize_to_utc():
    india = timezone(timedelta(hours=5, minutes=30))
    article = RawArticle(
        source="demo",
        url="https://example.test/a",
        fetched_at=datetime(2026, 1, 1, 5, 30, tzinfo=india),
        published_at=datetime(2026, 1, 1, 5, 30, tzinfo=india),
    )
    assert article.fetched_at == datetime(2026, 1, 1, tzinfo=UTC)
    assert article.published_at == datetime(2026, 1, 1, tzinfo=UTC)


def test_api_timestamp_metadata_normalizes_to_utc_and_rejects_naive_values():
    india = timezone(timedelta(hours=5, minutes=30))
    metadata = FreshnessMetadata(
        generated_at=datetime(2026, 1, 1, 5, 30, tzinfo=india),
        data_as_of=None,
        stale=False,
        no_data=True,
        data_mode="DEMO",
    )
    assert metadata.generated_at == datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValidationError):
        FreshnessMetadata(
            generated_at=datetime(2026, 1, 1),
            data_as_of=None,
            stale=False,
            no_data=True,
            data_mode="DEMO",
        )


def test_normalized_article_keeps_the_initial_article_import_compatible():
    from geotrade.domain import Article

    assert Article is NormalizedArticle


def test_gti_no_data_is_not_a_zero_score():
    with pytest.raises(ValidationError):
        GTIRecord(
            day=date(2026, 1, 1),
            scope="GLOBAL",
            region="GLOBAL",
            status="NO_DATA",
            score=0,
            formula_version="test",
            calculated_at=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_run_and_stage_contracts_retain_sanitized_errors():
    error = {"code": "STAGE_ERROR", "message": "Stage failed."}
    partial_stage = StageResult(
        stage_name="test",
        status="PARTIAL",
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        finished_at=datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
        error_count=2,
        errors=(error,),
    )
    partial_run = JobRun(
        job_name="test",
        status="PARTIAL",
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        finished_at=datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
        error_count=2,
        errors=(error,),
    )
    assert partial_stage.error_count == partial_run.error_count == 2
    with pytest.raises(ValidationError, match="at least one error"):
        StageResult(
            stage_name="test",
            status="PARTIAL",
            started_at=datetime(2026, 1, 1, tzinfo=UTC),
            finished_at=datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
        )


def test_api_schemas_match_the_published_openapi_components():
    schemas = OPENAPI["components"]["schemas"]
    for name, model in RESPONSE_MODELS.items():
        published = schemas[name]
        assert set(published["properties"]) == set(model.model_fields)
        required_fields = {
            field_name for field_name, field in model.model_fields.items() if field.is_required()
        }
        assert set(published["required"]) == required_fields


@pytest.mark.parametrize(
    ("operation_id", "response_model"),
    [
        ("getDashboardSummary", DashboardSummaryResponse),
        ("listDashboardEvents", EventsResponse),
        ("getDashboardEvent", EventDetailResponse),
        ("listDashboardRegions", RegionsResponse),
        ("getRegionDetails", RegionDetailsResponse),
        ("listGtiRecords", GTIResponse),
        ("listMarketPredictions", MarketPredictionsResponse),
        ("getMarketTimeline", MarketTimelineResponse),
        ("getSystemStatus", SystemStatusResponse),
    ],
)
def test_each_dashboard_route_has_a_valid_demo_example(operation_id, response_model):
    operation = next(
        operation
        for path in OPENAPI["paths"].values()
        for operation in path.values()
        if operation["operationId"] == operation_id
    )
    response_ref = operation["responses"]["200"]["$ref"].split("/")[-1]
    examples = OPENAPI["components"]["responses"][response_ref]["content"]["application/json"][
        "examples"
    ]
    assert examples
    for example in examples.values():
        assert example["summary"].lower().startswith(("demo", "explicit demo"))
        response_model.model_validate(example["value"])


def test_openapi_contains_the_nine_versioned_dashboard_routes():
    assert set(OPENAPI["paths"]) == {
        "/api/v1/dashboard/summary",
        "/api/v1/dashboard/events",
        "/api/v1/dashboard/events/{event_id}",
        "/api/v1/dashboard/regions",
        "/api/v1/dashboard/regions/{region}/details",
        "/api/v1/dashboard/gti",
        "/api/v1/market/predictions",
        "/api/v1/market/timeline",
        "/api/v1/system/status",
    }


def test_api_response_datetime_requires_timezone_and_normalizes_to_utc():
    india = timezone(timedelta(hours=5, minutes=30))
    response = SystemStatusResponse(
        checked_at=datetime(2026, 1, 1, 5, 30, tzinfo=india),
        state="HEALTHY",
        last_successful_run=None,
        storage_available=True,
    )
    assert response.checked_at == datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValidationError):
        SystemStatusResponse(
            checked_at=datetime(2026, 1, 1),
            state="HEALTHY",
            last_successful_run=None,
            storage_available=True,
        )


def test_api_error_contract_is_stable_and_does_not_accept_extra_fields():
    error_schema = OPENAPI["components"]["schemas"]["ApiErrorResponse"]
    assert set(error_schema["properties"]) == {"error"}
    error_ref = error_schema["properties"]["error"]["$ref"].split("/")[-1]
    assert set(OPENAPI["components"]["schemas"][error_ref]["required"]) == {
        "code",
        "message",
        "request_id",
    }
    with pytest.raises(ValidationError):
        api_contracts.ApiError(code="INTERNAL_ERROR", message="Error.", request_id=None, trace="x")
