"""Pipeline adapters for Dev2 news and market ingestion services."""

from collections.abc import Callable
from datetime import UTC, datetime

from geotrade.domain import JobStatus, SanitizedError, StageResult, StageStatus
from geotrade.ingestion.adapters import make_news_adapter
from geotrade.ingestion.market import MarketDataService
from geotrade.ingestion.news import NewsIngestionService
from geotrade.ingestion.ports import MarketDataAdapter, NewsSourceAdapter
from geotrade.ingestion.repositories import BufferedMarketRepository, BufferedNewsRepository
from geotrade.ingestion.settings import MarketIngestionSettings, NewsIngestionSettings
from geotrade.pipeline import PipelineContext
from geotrade.repositories import IngestionReadRepository


class NewsIngestionStage:
    def __init__(
        self,
        repository: IngestionReadRepository,
        settings: NewsIngestionSettings,
        adapter: NewsSourceAdapter | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._repository = repository
        self._settings = settings
        self._adapter = adapter or make_news_adapter(settings)
        self._clock = clock

    @property
    def name(self) -> str:
        return "news-ingestion"

    def run(self, context: PipelineContext) -> StageResult:
        started_at = self._clock()
        repository = BufferedNewsRepository(self._repository, context, self._clock)
        result = NewsIngestionService(
            self._adapter, repository, self._settings, now=self._clock
        ).ingest_latest()
        repository.stage_batch()
        return _stage_result(
            self.name,
            result.status,
            result.accepted + result.duplicate + result.rejected,
            result.rejected,
            result.error_summary,
            started_at,
            self._clock(),
        )


class MarketIngestionStage:
    def __init__(
        self,
        repository: IngestionReadRepository,
        instrument: str,
        adapter: MarketDataAdapter,
        settings: MarketIngestionSettings | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._repository = repository
        self._instrument = instrument
        self._adapter = adapter
        self._settings = settings
        self._clock = clock
        self._sleep = sleep

    @property
    def name(self) -> str:
        return f"market-ingestion:{self._instrument}"

    def run(self, context: PipelineContext) -> StageResult:
        started_at = self._clock()
        repository = BufferedMarketRepository(self._repository, context)
        service = MarketDataService(
            self._adapter,
            repository,
            self._settings,
            now=self._clock,
            **({"sleep": self._sleep} if self._sleep is not None else {}),
        )
        result = service.refresh_daily(self._instrument)
        repository.stage_batch()
        return _stage_result(
            self.name,
            result.status,
            result.accepted + result.duplicate + result.rejected,
            result.rejected,
            result.error_summary,
            started_at,
            self._clock(),
        )


def _stage_result(
    name: str,
    job_status: JobStatus,
    records_processed: int,
    rejected: int,
    error_summary: str | None,
    started_at: datetime,
    finished_at: datetime,
) -> StageResult:
    if job_status is JobStatus.FAILED:
        status = StageStatus.FAILED
    elif job_status is JobStatus.PARTIAL:
        status = StageStatus.PARTIAL
    else:
        status = StageStatus.SUCCEEDED
    error_count = rejected + int(error_summary is not None)
    if status is StageStatus.FAILED:
        error_count = max(1, error_count)
    errors: tuple[SanitizedError, ...] = ()
    if error_count:
        message = (
            "The provider ingestion request did not complete."
            if error_summary
            else "One or more provider records were rejected or quarantined."
        )
        errors = (
            SanitizedError(
                code="INGESTION_FAILED" if error_summary else "RECORD_REJECTED",
                message=message,
            ),
        )
    return StageResult(
        stage_name=name,
        status=status,
        started_at=started_at,
        finished_at=max(started_at, finished_at),
        records_processed=records_processed,
        error_count=error_count,
        errors=errors,
    )
