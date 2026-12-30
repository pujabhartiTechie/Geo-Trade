"""Persistence ports shared by pipeline, service, and integration modules."""

from datetime import date, datetime
from typing import Protocol, TypeVar

from geotrade.domain import (
    ClusterAssignment,
    Event,
    FeatureVector,
    GTIRecord,
    IngestionProgress,
    JobRun,
    MarketObservation,
    NarrativeCluster,
    NLPResult,
    NormalizedArticle,
    PipelineWriteBatch,
    Prediction,
    ProviderCheckpoint,
    RawArticle,
    RegionAssetMapping,
    StageResult,
)
from geotrade.read_models import DashboardSnapshot, EventReadModel

RecordT = TypeVar("RecordT")
RecordId = int | str


class Repository(Protocol[RecordT]):
    def add(self, record: RecordT) -> None: ...

    def get(self, record_id: RecordId) -> RecordT | None: ...

    def list(self) -> tuple[RecordT, ...]: ...


class RawArticleRepository(Repository[RawArticle], Protocol): ...


class NormalizedArticleRepository(Repository[NormalizedArticle], Protocol): ...


class EventRepository(Protocol):
    def add(self, record: Event) -> None: ...

    def get(self, record_id: RecordId) -> EventReadModel | None: ...

    def list(self) -> tuple[EventReadModel, ...]: ...


class NLPResultRepository(Repository[NLPResult], Protocol): ...


class ClusterAssignmentRepository(Repository[ClusterAssignment], Protocol): ...


class NarrativeClusterRepository(Repository[NarrativeCluster], Protocol): ...


class GTIRepository(Repository[GTIRecord], Protocol): ...


class MarketObservationRepository(Repository[MarketObservation], Protocol): ...


class FeatureVectorRepository(Repository[FeatureVector], Protocol): ...


class PredictionRepository(Repository[Prediction], Protocol): ...


class JobRunRepository(Repository[JobRun], Protocol): ...


class AssetMappingRepository(Protocol):
    def add(self, mapping: RegionAssetMapping) -> None: ...

    def get(self, record_id: RecordId) -> RegionAssetMapping | None: ...

    def list(self) -> tuple[RegionAssetMapping, ...]: ...


class DashboardReadRepository(Protocol):
    def load_dashboard_snapshot(self) -> DashboardSnapshot: ...


class IngestionReadRepository(Protocol):
    def list_articles_for_analysis(self) -> tuple[tuple[int, NormalizedArticle], ...]: ...

    def find_by_url(self, url: str) -> NormalizedArticle | None: ...

    def find_by_source_provider_id(
        self, source: str, provider_article_id: str
    ) -> NormalizedArticle | None: ...

    def find_by_content_hash(
        self, content_hash: str, since: datetime, until: datetime
    ) -> list[NormalizedArticle]: ...

    def find_market_observation(
        self, instrument: str, timestamp: datetime
    ) -> MarketObservation | None: ...

    def get_progress(
        self, provider: str, start_day: date, end_day: date
    ) -> IngestionProgress | None: ...

    def get_last_success(self, provider: str) -> datetime | None: ...

    def get_checkpoint(self, provider: str) -> ProviderCheckpoint | None: ...


class UnitOfWork(Protocol):
    raw_articles: RawArticleRepository
    articles: NormalizedArticleRepository
    events: EventRepository
    nlp_results: NLPResultRepository
    cluster_assignments: ClusterAssignmentRepository
    narrative_clusters: NarrativeClusterRepository
    gti_records: GTIRepository
    market_observations: MarketObservationRepository
    feature_vectors: FeatureVectorRepository
    predictions: PredictionRepository
    asset_mappings: AssetMappingRepository
    job_runs: JobRunRepository

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def __enter__(self) -> "UnitOfWork": ...

    def __exit__(self, exc_type, exc_value, traceback) -> bool: ...


class TransactionalStore(DashboardReadRepository, IngestionReadRepository, Protocol):
    def write_batch(self, batch: PipelineWriteBatch) -> None: ...

    def start_job_run(self, job: JobRun) -> int: ...

    def finish_job_run(
        self,
        job_id: int,
        job: JobRun,
        stages: tuple[StageResult, ...],
        batch: PipelineWriteBatch | None = None,
    ) -> None: ...
