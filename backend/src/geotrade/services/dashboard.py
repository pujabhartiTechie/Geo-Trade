"""Read-only dashboard composition over cache snapshots or committed repositories."""

import logging
from datetime import UTC, datetime

from sqlalchemy.exc import SQLAlchemyError

from geotrade.api_contracts import (
    AssetMapping,
    DashboardEvent,
    DashboardSummaryResponse,
    DataMode,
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
    ServiceState,
    SystemStatusResponse,
)
from geotrade.cache import DashboardCache
from geotrade.config import Settings
from geotrade.domain import GTIScope, JobRun, JobStatus
from geotrade.errors import (
    CacheUnavailableError,
    InvalidParameterError,
    RecordNotFoundError,
    StorageUnavailableError,
)
from geotrade.read_models import DashboardSnapshot, EventReadModel
from geotrade.repositories import DashboardReadRepository

logger = logging.getLogger(__name__)


class DashboardService:
    def __init__(
        self,
        repository: DashboardReadRepository,
        cache: DashboardCache,
        settings: Settings,
    ) -> None:
        self._repository = repository
        self._cache = cache
        self._settings = settings

    def summary(self) -> DashboardSummaryResponse:
        snapshot, mode = self._snapshot()
        regions = self._regions(snapshot)
        global_gti = self._latest_gti(
            record for record in snapshot.gti_records if record.scope is GTIScope.GLOBAL
        )
        events = sorted(snapshot.events, key=_event_sort_key)[:5]
        return DashboardSummaryResponse(
            freshness=self._freshness(snapshot, mode, not any((global_gti, events, regions))),
            global_gti=_gti(global_gti) if global_gti else None,
            active_events_count=len(snapshot.events),
            regions_count=len(regions),
            top_events=tuple(_event(event) for event in events),
        )

    def events(
        self,
        region: str | None,
        category: str | None,
        from_time: datetime | None,
        to_time: datetime | None,
        limit: int,
        offset: int,
    ) -> EventsResponse:
        _validate_time_range(from_time, to_time)
        snapshot, mode = self._snapshot()
        items = [
            event
            for event in snapshot.events
            if (region is None or event.region == region)
            and (category is None or event.event_type == category)
            and _in_datetime_range(event.occurred_at, from_time, to_time)
        ]
        items.sort(key=_event_sort_key)
        page = items[offset : offset + limit]
        return EventsResponse(
            freshness=self._freshness(snapshot, mode, not items),
            pagination=_pagination(offset, limit, len(items)),
            items=tuple(_event(event) for event in page),
        )

    def event(self, event_id: int) -> EventDetailResponse:
        snapshot, mode = self._snapshot()
        match = next((event for event in snapshot.events if event.event_id == event_id), None)
        if match is None:
            raise RecordNotFoundError()
        return EventDetailResponse(
            freshness=self._freshness(snapshot, mode, False),
            event=_event(match),
        )

    def regions(self) -> RegionsResponse:
        snapshot, mode = self._snapshot()
        summaries = self._regions(snapshot)
        return RegionsResponse(
            freshness=self._freshness(snapshot, mode, not summaries),
            items=tuple(summaries),
        )

    def region_details(self, region: str) -> RegionDetailsResponse:
        snapshot, mode = self._snapshot()
        events = tuple(event for event in snapshot.events if event.region == region)
        mappings = tuple(mapping for mapping in snapshot.asset_mappings if mapping.region == region)
        predictions = tuple(
            prediction for prediction in snapshot.predictions if prediction.region == region
        )
        latest_gti = self._latest_gti(
            record
            for record in snapshot.gti_records
            if record.scope is GTIScope.REGION and record.region == region
        )
        return RegionDetailsResponse(
            freshness=self._freshness(
                snapshot, mode, not any((events, mappings, predictions, latest_gti))
            ),
            region=region,
            assets=tuple(
                AssetMapping(
                    instrument=mapping.instrument,
                    asset_class=mapping.asset_class,
                    display_name=mapping.display_name,
                )
                for mapping in mappings
            ),
            events=tuple(_event(event) for event in sorted(events, key=_event_sort_key)),
            latest_gti=_gti(latest_gti) if latest_gti else None,
            predictions=tuple(
                _prediction(prediction)
                for prediction in sorted(
                    predictions, key=lambda record: record.timestamp, reverse=True
                )
            ),
        )

    def gti(
        self,
        region: str | None,
        from_time: datetime | None,
        to_time: datetime | None,
        limit: int,
        offset: int,
    ) -> GTIResponse:
        _validate_time_range(from_time, to_time)
        snapshot, mode = self._snapshot()
        from_day = from_time.astimezone(UTC).date() if from_time else None
        to_day = to_time.astimezone(UTC).date() if to_time else None
        records = [
            record
            for record in snapshot.gti_records
            if (region is None or record.region == region)
            and (from_day is None or record.day >= from_day)
            and (to_day is None or record.day <= to_day)
        ]
        records.sort(key=lambda item: (-item.day.toordinal(), item.region))
        page = records[offset : offset + limit]
        return GTIResponse(
            freshness=self._freshness(snapshot, mode, not records),
            pagination=_pagination(offset, limit, len(records)),
            items=tuple(_gti(record) for record in page),
        )

    def predictions(
        self,
        instrument: str | None,
        region: str | None,
        horizon: str | None,
        limit: int,
        offset: int,
    ) -> MarketPredictionsResponse:
        snapshot, mode = self._snapshot()
        records = [
            prediction
            for prediction in snapshot.predictions
            if (instrument is None or prediction.instrument == instrument)
            and (region is None or prediction.region == region)
            and (horizon is None or prediction.horizon == horizon)
        ]
        records.sort(
            key=lambda item: (
                -item.timestamp.timestamp(),
                item.instrument,
                item.region,
                item.horizon,
                item.model_version,
                item.feature_version,
            )
        )
        page = records[offset : offset + limit]
        return MarketPredictionsResponse(
            freshness=self._freshness(snapshot, mode, not records),
            pagination=_pagination(offset, limit, len(records)),
            items=tuple(_prediction(record) for record in page),
        )

    def timeline(
        self,
        instrument: str,
        from_time: datetime,
        to_time: datetime,
    ) -> MarketTimelineResponse:
        _validate_time_range(from_time, to_time, required=True)
        snapshot, mode = self._snapshot()
        observations = tuple(
            MarketObservationItem(
                instrument=item.instrument,
                timestamp=item.timestamp,
                open=item.open,
                high=item.high,
                low=item.low,
                close=item.close,
                period_return=item.period_return,
                volatility=item.volatility,
            )
            for item in sorted(snapshot.market_observations, key=lambda value: value.timestamp)
            if item.instrument == instrument and from_time <= item.timestamp <= to_time
        )
        predictions = tuple(
            _prediction(item)
            for item in sorted(snapshot.predictions, key=lambda value: value.timestamp)
            if item.instrument == instrument and from_time <= item.timestamp <= to_time
        )
        return MarketTimelineResponse(
            freshness=self._freshness(snapshot, mode, not any((observations, predictions))),
            instrument=instrument,
            observations=observations,
            predictions=predictions,
        )

    def system_status(self) -> SystemStatusResponse:
        snapshot, _ = self._snapshot()
        last_success = max(
            (
                run
                for run in snapshot.job_runs
                if run.status is JobStatus.SUCCEEDED and run.finished_at is not None
            ),
            key=lambda run: run.finished_at or datetime.min.replace(tzinfo=UTC),
            default=None,
        )
        latest_by_job: dict[str, JobRun] = {}
        for run in snapshot.job_runs:
            current = latest_by_job.get(run.job_name)
            if current is None or (run.started_at or datetime.min.replace(tzinfo=UTC)) > (
                current.started_at or datetime.min.replace(tzinfo=UTC)
            ):
                latest_by_job[run.job_name] = run
        state = (
            ServiceState.HEALTHY
            if latest_by_job
            and all(run.status is JobStatus.SUCCEEDED for run in latest_by_job.values())
            else ServiceState.DEGRADED
        )
        return SystemStatusResponse(
            checked_at=datetime.now(UTC),
            state=state,
            last_successful_run=_job_run(last_success) if last_success else None,
            storage_available=True,
        )

    def _snapshot(self) -> tuple[DashboardSnapshot, DataMode]:
        try:
            snapshot = self._cache.get_snapshot()
        except CacheUnavailableError:
            logger.warning("Dashboard cache unavailable; using committed repository data")
            snapshot = None
        if snapshot is not None:
            return snapshot, DataMode.CACHE
        try:
            return self._repository.load_dashboard_snapshot(), DataMode.DATABASE
        except SQLAlchemyError as exc:
            raise StorageUnavailableError() from exc

    def _freshness(
        self, snapshot: DashboardSnapshot, mode: DataMode, no_data: bool
    ) -> FreshnessMetadata:
        threshold = self._settings.stale_after_seconds
        stale = (
            threshold is not None
            and (datetime.now(UTC) - snapshot.generated_at).total_seconds() > threshold
        )
        return FreshnessMetadata(
            generated_at=snapshot.generated_at,
            data_as_of=snapshot.data_as_of,
            stale=stale,
            no_data=no_data,
            data_mode=mode,
        )

    @classmethod
    def _regions(cls, snapshot: DashboardSnapshot) -> list[RegionSummary]:
        region_names = {event.region for event in snapshot.events if event.region is not None}
        region_names.update(
            record.region for record in snapshot.gti_records if record.scope is GTIScope.REGION
        )
        region_names.update(prediction.region for prediction in snapshot.predictions)
        region_names.update(mapping.region for mapping in snapshot.asset_mappings)
        summaries: list[RegionSummary] = []
        for region in sorted(region_names):
            events = [event for event in snapshot.events if event.region == region]
            latest_gti = cls._latest_gti(
                record
                for record in snapshot.gti_records
                if record.scope is GTIScope.REGION and record.region == region
            )
            summaries.append(
                RegionSummary(
                    region=region,
                    event_count=len(events),
                    latest_gti=_gti(latest_gti) if latest_gti else None,
                )
            )
        return summaries

    @staticmethod
    def _latest_gti(records):
        return max(records, key=lambda record: (record.day, record.calculated_at), default=None)


def _event_sort_key(event: EventReadModel) -> tuple[bool, float, int]:
    if event.occurred_at is None:
        return True, 0, event.event_id
    return False, -event.occurred_at.timestamp(), event.event_id


def _event(record: EventReadModel) -> DashboardEvent:
    return DashboardEvent(
        event_id=record.event_id,
        event_type=record.event_type,
        category=record.event_type,
        title=record.title,
        summary=record.summary,
        region=record.region,
        country_code=record.country_code,
        occurred_at=record.occurred_at,
        severity=record.severity,
        arc=None,
    )


def _gti(record) -> GTIItem:
    return GTIItem(
        day=record.day,
        scope=record.scope,
        region=record.region,
        status=record.status,
        score=record.score,
        components=record.components,
        formula_version=record.formula_version,
        calculated_at=record.calculated_at,
    )


def _prediction(record) -> PredictionItem:
    return PredictionItem(
        instrument=record.instrument,
        region=record.region,
        timestamp=record.timestamp,
        horizon=record.horizon,
        volatility_risk=record.volatility_risk,
        bias=record.bias,
        risk_regime=record.risk_regime,
        confidence=record.confidence,
        model_version=record.model_version,
        feature_version=record.feature_version,
    )


def _job_run(record: JobRun) -> JobRunSummary:
    return JobRunSummary(
        job_name=record.job_name,
        status=record.status,
        started_at=record.started_at,
        finished_at=record.finished_at,
        records_processed=record.records_processed,
        error_count=record.error_count,
    )


def _pagination(offset: int, limit: int, total: int) -> PaginationMetadata:
    return PaginationMetadata(
        offset=offset,
        limit=limit,
        total=total,
        has_more=offset + limit < total,
    )


def _in_datetime_range(
    timestamp: datetime | None, from_time: datetime | None, to_time: datetime | None
) -> bool:
    if timestamp is None:
        return from_time is None and to_time is None
    return (from_time is None or timestamp >= from_time) and (
        to_time is None or timestamp <= to_time
    )


def _validate_time_range(
    from_time: datetime | None, to_time: datetime | None, required: bool = False
) -> None:
    if required and (from_time is None or to_time is None):
        raise InvalidParameterError()
    for timestamp in (from_time, to_time):
        if timestamp is not None and (timestamp.tzinfo is None or timestamp.utcoffset() is None):
            raise InvalidParameterError()
    if from_time is not None and to_time is not None and from_time > to_time:
        raise InvalidParameterError()
