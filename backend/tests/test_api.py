import asyncio
from datetime import UTC, datetime

import httpx
from sqlalchemy.exc import OperationalError

from geotrade.api.app import create_app
from geotrade.config import Settings
from geotrade.domain import GTIRecord, JobRun, JobStatus, MarketObservation, Prediction
from geotrade.errors import CacheUnavailableError
from geotrade.read_models import (
    AssetMappingReadModel,
    DashboardSnapshot,
    EventReadModel,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class MemoryRepository:
    def __init__(self, snapshot: DashboardSnapshot | None = None) -> None:
        self.snapshot = snapshot or DashboardSnapshot(generated_at=NOW, data_as_of=None)
        self.read_calls = 0
        self.write_calls = 0
        self.unavailable = False
        self.unexpected = False

    def load_dashboard_snapshot(self) -> DashboardSnapshot:
        self.read_calls += 1
        if self.unavailable:
            raise OperationalError("read", {}, RuntimeError("demo storage outage"))
        if self.unexpected:
            raise RuntimeError("private diagnostic detail")
        return self.snapshot


class MemoryCache:
    def __init__(self, snapshot: DashboardSnapshot | None = None) -> None:
        self.snapshot = snapshot
        self.unavailable = False

    def get_snapshot(self) -> DashboardSnapshot | None:
        if self.unavailable:
            raise CacheUnavailableError()
        return self.snapshot

    def replace_snapshot(self, snapshot: DashboardSnapshot) -> None:
        self.snapshot = snapshot


class ApiClient:
    def __init__(self, app) -> None:
        self._app = app

    def get(self, path: str) -> httpx.Response:
        async def send():
            transport = httpx.ASGITransport(app=self._app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.get(path)

        return asyncio.run(send())


def _client(repository=None, cache=None) -> ApiClient:
    app = create_app(
        settings=Settings(database_url="sqlite://", stale_after_seconds=None),
        repository=repository or MemoryRepository(),
        cache=cache or MemoryCache(),
    )
    return ApiClient(app)


def test_read_only_dashboard_routes_use_repository_without_write_or_inference():
    repository = MemoryRepository()
    client = _client(repository)
    paths = (
        "/api/v1/dashboard/summary",
        "/api/v1/dashboard/events",
        "/api/v1/dashboard/events/1",
        "/api/v1/dashboard/regions",
        "/api/v1/dashboard/regions/DEMO_REGION/details",
        "/api/v1/dashboard/gti",
        "/api/v1/market/predictions",
        "/api/v1/market/timeline?instrument=DEMO&from=2026-01-01T00:00:00Z&to=2026-01-02T00:00:00Z",
        "/api/v1/system/status",
    )

    responses = [client.get(path) for path in paths]

    assert [response.status_code for response in responses] == [
        200,
        200,
        404,
        200,
        200,
        200,
        200,
        200,
        200,
    ]
    assert repository.read_calls == len(paths)
    assert repository.write_calls == 0
    for response in (responses[0], responses[1], responses[3], responses[5], responses[6]):
        assert response.json()["freshness"]["data_mode"] == "DATABASE"


def test_cache_miss_and_cache_outage_fall_back_to_committed_repository_data():
    repository = MemoryRepository()
    cache = MemoryCache()
    cache.unavailable = True

    response = _client(repository, cache).get("/api/v1/dashboard/summary")

    assert response.status_code == 200
    assert response.json()["freshness"]["data_mode"] == "DATABASE"
    assert repository.read_calls == 1


def test_cache_hit_is_labeled_as_cache_data():
    repository = MemoryRepository()
    cache = MemoryCache(repository.snapshot)

    response = _client(repository, cache).get("/api/v1/dashboard/summary")

    assert response.status_code == 200
    assert response.json()["freshness"]["data_mode"] == "CACHE"
    assert repository.read_calls == 0


def test_region_and_market_responses_compose_only_stored_demo_records():
    event_time = datetime(2026, 1, 1, 12, tzinfo=UTC)
    snapshot = DashboardSnapshot(
        generated_at=NOW,
        data_as_of=event_time,
        events=(
            EventReadModel(
                event_id=1,
                event_type="DEMO_EVENT",
                title="Demo event",
                summary="Test-only stored event.",
                region="DEMO_REGION",
                country_code=None,
                occurred_at=event_time,
                severity=0.5,
            ),
        ),
        gti_records=(
            GTIRecord(
                day=NOW.date(),
                scope="REGION",
                region="DEMO_REGION",
                status="OK",
                score=25,
                formula_version="demo-fixture",
                calculated_at=NOW,
            ),
        ),
        market_observations=(
            MarketObservation(
                instrument="DEMO_ASSET",
                timestamp=event_time,
                close=1,
            ),
        ),
        predictions=(
            Prediction(
                instrument="DEMO_ASSET",
                region="DEMO_REGION",
                timestamp=event_time,
                horizon="DEMO_HORIZON",
                volatility_risk=0.5,
                bias="NEUTRAL",
                risk_regime="MEDIUM",
                confidence=0.5,
                model_version="demo-fixture",
                feature_version="demo-fixture",
            ),
        ),
        asset_mappings=(
            AssetMappingReadModel(
                region="DEMO_REGION",
                instrument="DEMO_ASSET",
                asset_class="DEMO_CLASS",
                display_name="Demo asset",
            ),
        ),
    )
    repository = MemoryRepository(snapshot)
    client = _client(repository)

    details = client.get("/api/v1/dashboard/regions/DEMO_REGION/details").json()
    predictions = client.get(
        "/api/v1/market/predictions?instrument=DEMO_ASSET&region=DEMO_REGION&horizon=DEMO_HORIZON"
    ).json()
    timeline = client.get(
        "/api/v1/market/timeline?instrument=DEMO_ASSET&from=2026-01-01T00:00:00Z&to=2026-01-02T00:00:00Z"
    ).json()

    assert details["assets"][0]["instrument"] == "DEMO_ASSET"
    assert details["events"][0]["category"] == "DEMO_EVENT"
    assert details["events"][0]["arc"] is None
    assert details["latest_gti"]["score"] == 25
    assert details["predictions"][0]["horizon"] == "DEMO_HORIZON"
    assert predictions["pagination"]["total"] == 1
    assert predictions["items"][0]["instrument"] == "DEMO_ASSET"
    assert timeline["observations"][0]["close"] == 1
    assert timeline["predictions"][0]["model_version"] == "demo-fixture"


def test_gti_api_distinguishes_no_record_from_a_valid_zero_score():
    empty = _client().get("/api/v1/dashboard/summary").json()
    zero_record = GTIRecord(
        day=NOW.date(),
        scope="GLOBAL",
        region="GLOBAL",
        status="OK",
        score=0,
        formula_version="test-formula",
        calculated_at=NOW,
    )
    available = _client(
        MemoryRepository(
            DashboardSnapshot(generated_at=NOW, data_as_of=NOW, gti_records=(zero_record,))
        )
    ).get("/api/v1/dashboard/summary").json()

    assert empty["global_gti"] is None
    assert empty["freshness"]["no_data"] is True
    assert available["global_gti"]["status"] == "OK"
    assert available["global_gti"]["score"] == 0
    assert available["freshness"]["no_data"] is False


def test_prediction_api_reports_missing_records_as_no_data():
    response = _client().get("/api/v1/market/predictions")

    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["pagination"]["total"] == 0
    assert response.json()["freshness"]["no_data"] is True


def test_event_summary_is_returned_from_stored_article_projection():
    event = EventReadModel(
        event_id=1,
        event_type="MILITARY_ACTION",
        title="Stored event headline",
        summary="Stored source summary.",
        region="DEMO_REGION",
        country_code=None,
        occurred_at=NOW,
        severity=0.7,
    )
    client = _client(
        MemoryRepository(
            DashboardSnapshot(generated_at=NOW, data_as_of=NOW, events=(event,))
        )
    )

    summary = client.get("/api/v1/dashboard/summary").json()
    detail = client.get("/api/v1/dashboard/events/1").json()

    assert summary["top_events"][0]["summary"] == "Stored source summary."
    assert detail["event"]["summary"] == "Stored source summary."


def test_event_category_filter_returns_only_matching_category():
    events = tuple(
        EventReadModel(
            event_id=index,
            event_type=category,
            title=f"Stored {category.lower()} event",
            summary=None,
            region="DEMO_REGION",
            country_code=None,
            occurred_at=NOW,
            severity=0.5,
        )
        for index, category in enumerate(("MILITARY_ACTION", "POLITICAL_INSTABILITY"), start=1)
    )
    client = _client(
        MemoryRepository(DashboardSnapshot(generated_at=NOW, data_as_of=NOW, events=events))
    )

    response = client.get("/api/v1/dashboard/events?category=MILITARY_ACTION").json()

    assert response["pagination"]["total"] == 1
    assert [item["category"] for item in response["items"]] == ["MILITARY_ACTION"]


def test_system_status_degrades_when_any_pipeline_has_a_latest_failed_run():
    successful_market = JobRun(
        job_name="market-refresh",
        status=JobStatus.SUCCEEDED,
        started_at=NOW,
        finished_at=NOW,
    )
    failed_news = JobRun(
        job_name="news-refresh",
        status=JobStatus.FAILED,
        started_at=NOW,
        finished_at=NOW,
        error_count=1,
        error_summary="provider unavailable",
    )
    client = _client(
        MemoryRepository(
            DashboardSnapshot(
                generated_at=NOW,
                data_as_of=None,
                job_runs=(successful_market, failed_news),
            )
        )
    )

    response = client.get("/api/v1/system/status").json()

    assert response["storage_available"] is True
    assert response["state"] == "DEGRADED"


def test_prediction_filter_and_pagination_are_validated():
    client = _client()

    response = client.get("/api/v1/market/predictions?instrument=DEMO&limit=101")

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_PARAMETER"
    assert response.json()["error"]["request_id"]


def test_naive_timestamps_and_reversed_ranges_return_stable_400_errors():
    client = _client()

    naive = client.get(
        "/api/v1/market/timeline?instrument=DEMO&from=2026-01-01T00:00:00&to=2026-01-02T00:00:00Z"
    )
    reversed_range = client.get(
        "/api/v1/market/timeline?instrument=DEMO&from=2026-01-02T00:00:00Z&to=2026-01-01T00:00:00Z"
    )

    assert naive.status_code == reversed_range.status_code == 400
    assert naive.json()["error"]["code"] == reversed_range.json()["error"]["code"]


def test_missing_record_uses_stable_error_shape():
    response = _client().get("/api/v1/dashboard/events/55")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
    assert set(response.json()["error"]) == {"code", "message", "request_id"}


def test_unavailable_storage_uses_stable_503_error_shape():
    repository = MemoryRepository()
    repository.unavailable = True

    response = _client(repository).get("/api/v1/dashboard/summary")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "STORAGE_UNAVAILABLE"
    assert "private diagnostic" not in response.text


def test_unexpected_error_never_exposes_internal_details_or_stack_trace():
    repository = MemoryRepository()
    repository.unexpected = True

    response = _client(repository).get("/api/v1/dashboard/summary")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "private diagnostic" not in response.text
    assert "Traceback" not in response.text


def test_published_fastapi_schema_contains_only_versioned_get_routes():
    schema = _client().get("/openapi.json").json()

    assert set(schema["paths"]) == {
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
    assert all(set(path) == {"get"} for path in schema["paths"].values())
    prediction_params = schema["paths"]["/api/v1/market/predictions"]["get"]["parameters"]
    assert ("horizon", "query") in {
        (parameter["name"], parameter["in"]) for parameter in prediction_params
    }
