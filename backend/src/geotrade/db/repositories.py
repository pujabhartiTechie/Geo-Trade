"""SQLAlchemy adapters implementing the persistence-independent repository ports."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Generic, Literal, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from geotrade.db.tables import (
    ArticleRow,
    AssetMappingRow,
    ClusterAssignmentRow,
    EventRow,
    FeatureVectorRow,
    GTIRecordRow,
    IngestionProgressRow,
    JobRunRow,
    MarketObservationRow,
    NarrativeClusterRow,
    NLPResultRow,
    PredictionRow,
    ProviderCheckpointRow,
    QuarantinedArticleRow,
    RawArticleRow,
    StageResultRow,
)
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
    SanitizedError,
    StageResult,
)
from geotrade.read_models import (
    AssetMappingReadModel,
    DashboardSnapshot,
    EventReadModel,
)
from geotrade.repositories import RecordId, TransactionalStore, UnitOfWork

T = TypeVar("T")
R = TypeVar("R")


class SqlAlchemyRepository(Generic[T, R]):
    def __init__(
        self,
        session: Session,
        row_type: type[R],
        to_row: Callable[[T], R],
        to_domain: Callable[[R], T],
    ) -> None:
        self._session = session
        self._row_type = row_type
        self._to_row = to_row
        self._to_domain = to_domain

    def add(self, record: T) -> None:
        self._session.add(self._to_row(record))

    def get(self, record_id: RecordId) -> T | None:
        row = self._session.get(self._row_type, record_id)
        return self._to_domain(row) if row is not None else None

    def list(self) -> tuple[T, ...]:
        rows = self._session.scalars(select(self._row_type)).all()
        return tuple(self._to_domain(row) for row in rows)


class SqlAlchemyEventRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, record: Event) -> None:
        self._session.add(
            EventRow(
                article_id=record.article_id,
                event_type=record.event_type,
                region=record.region,
                country_code=record.country_code,
                unresolved_reason=record.unresolved_reason,
                entities=list(record.entities),
                severity=record.severity,
                confidence=record.confidence,
            )
        )

    def get(self, record_id: RecordId) -> EventReadModel | None:
        row = self._session.get(EventRow, record_id)
        if row is None:
            return None
        article = self._session.get(ArticleRow, row.article_id)
        if article is None:
            return None
        return _event_read_model(row, article)

    def list(self) -> tuple[EventReadModel, ...]:
        rows = self._session.execute(
            select(EventRow, ArticleRow)
            .join(ArticleRow, EventRow.article_id == ArticleRow.article_id)
            .order_by(EventRow.event_id)
        ).all()
        return tuple(_event_read_model(event, article) for event, article in rows)


class SqlAlchemyUnitOfWork(UnitOfWork):
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session = session_factory()
        self.raw_articles = SqlAlchemyRepository(
            self._session, RawArticleRow, _raw_article_row, _raw_article
        )
        self.articles = SqlAlchemyRepository(self._session, ArticleRow, _article_row, _article)
        self.events = SqlAlchemyEventRepository(self._session)
        self.nlp_results = SqlAlchemyRepository(self._session, NLPResultRow, _nlp_row, _nlp)
        self.cluster_assignments = SqlAlchemyRepository(
            self._session,
            ClusterAssignmentRow,
            _cluster_assignment_row,
            _cluster_assignment,
        )
        self.narrative_clusters = SqlAlchemyRepository(
            self._session,
            NarrativeClusterRow,
            _narrative_cluster_row,
            _narrative_cluster,
        )
        self.gti_records = SqlAlchemyRepository(self._session, GTIRecordRow, _gti_row, _gti)
        self.market_observations = SqlAlchemyRepository(
            self._session,
            MarketObservationRow,
            _market_observation_row,
            _market_observation,
        )
        self.feature_vectors = SqlAlchemyRepository(
            self._session,
            FeatureVectorRow,
            _feature_vector_row,
            _feature_vector,
        )
        self.predictions = SqlAlchemyRepository(
            self._session, PredictionRow, _prediction_row, _prediction
        )
        self.asset_mappings = SqlAlchemyRepository(
            self._session, AssetMappingRow, _asset_mapping_row, _asset_mapping
        )
        self.job_runs = SqlAlchemyRepository(self._session, JobRunRow, _job_run_row, _job_run)

    def __enter__(self) -> "SqlAlchemyUnitOfWork":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> Literal[False]:
        if exc_type is not None:
            self.rollback()
        self._session.close()
        return False

    def commit(self) -> None:
        self._session.commit()

    def rollback(self) -> None:
        self._session.rollback()


class SqlAlchemyStore(TransactionalStore):
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def unit_of_work(self) -> SqlAlchemyUnitOfWork:
        return SqlAlchemyUnitOfWork(self._session_factory)

    def list_articles_for_analysis(self) -> tuple[tuple[int, NormalizedArticle], ...]:
        with self._session_factory() as session:
            rows = session.execute(
                select(ArticleRow.article_id, ArticleRow).where(
                    ~select(NLPResultRow.article_id)
                    .where(NLPResultRow.article_id == ArticleRow.article_id)
                    .exists()
                )
            ).all()
            return tuple((article_id, _article(row)) for article_id, row in rows)

    def find_by_url(self, url: str) -> NormalizedArticle | None:
        with self._session_factory() as session:
            row = session.scalar(select(ArticleRow).where(ArticleRow.url == url))
            return _article(row) if row is not None else None

    def find_by_source_provider_id(
        self, source: str, provider_article_id: str
    ) -> NormalizedArticle | None:
        with self._session_factory() as session:
            row = session.scalar(
                select(ArticleRow).where(
                    ArticleRow.source == source,
                    ArticleRow.provider_article_id == provider_article_id,
                )
            )
            return _article(row) if row is not None else None

    def find_by_content_hash(
        self, content_hash: str, since: datetime, until: datetime
    ) -> list[NormalizedArticle]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(ArticleRow)
                .where(
                    ArticleRow.content_hash == content_hash,
                    ArticleRow.published_at >= since,
                    ArticleRow.published_at <= until,
                )
                .order_by(ArticleRow.published_at, ArticleRow.article_id)
            ).all()
            return [_article(row) for row in rows]

    def find_market_observation(
        self, instrument: str, timestamp: datetime
    ) -> MarketObservation | None:
        with self._session_factory() as session:
            row = session.scalar(
                select(MarketObservationRow).where(
                    MarketObservationRow.instrument == instrument,
                    MarketObservationRow.timestamp == timestamp,
                )
            )
            return _market_observation(row) if row is not None else None

    def get_progress(
        self, provider: str, start_day: date, end_day: date
    ) -> IngestionProgress | None:
        with self._session_factory() as session:
            row = session.scalar(
                select(IngestionProgressRow).where(
                    IngestionProgressRow.provider == provider,
                    IngestionProgressRow.start_day == start_day,
                    IngestionProgressRow.end_day == end_day,
                )
            )
            return (
                IngestionProgress(
                    provider=row.provider,
                    start_day=row.start_day,
                    end_day=row.end_day,
                    completed_day=row.completed_day,
                    active_day=row.active_day,
                    cursor=row.cursor,
                )
                if row is not None
                else None
            )

    def get_last_success(self, provider: str) -> datetime | None:
        checkpoint = self.get_checkpoint(provider)
        return checkpoint.last_success_at if checkpoint is not None else None

    def get_checkpoint(self, provider: str) -> ProviderCheckpoint | None:
        with self._session_factory() as session:
            row = session.get(ProviderCheckpointRow, provider)
            return (
                ProviderCheckpoint(
                    provider=row.provider,
                    last_success_at=row.last_success_at,
                    window_start=row.window_start,
                    window_end=row.window_end,
                    cursor=row.cursor,
                )
                if row is not None
                else None
            )

    def write_batch(self, batch: PipelineWriteBatch) -> None:
        with self.unit_of_work() as uow:
            _add_batch(uow, batch)
            uow.commit()

    def start_job_run(self, job: JobRun) -> int:
        with self.unit_of_work() as uow:
            row = _job_run_row(job)
            uow._session.add(row)
            uow.commit()
            return row.job_id

    def finish_job_run(
        self,
        job_id: int,
        job: JobRun,
        stages: tuple[StageResult, ...],
        batch: PipelineWriteBatch | None = None,
    ) -> None:
        with self.unit_of_work() as uow:
            row = uow._session.get(JobRunRow, job_id)
            if row is None:
                raise ValueError(f"job run {job_id} does not exist")
            if batch is not None:
                _add_batch(uow, batch)
            row.status = job.status
            row.finished_at = job.finished_at
            row.records_processed = job.records_processed
            row.error_count = job.error_count
            row.errors = [error.model_dump() for error in job.errors]
            row.error_summary = job.error_summary
            for stage in stages:
                uow._session.add(
                    StageResultRow(
                        job_id=job_id,
                        stage_name=stage.stage_name,
                        status=stage.status,
                        started_at=stage.started_at,
                        finished_at=stage.finished_at,
                        records_processed=stage.records_processed,
                        error_count=stage.error_count,
                        errors=[error.model_dump() for error in stage.errors],
                    )
                )
            uow.commit()

    def load_dashboard_snapshot(self) -> DashboardSnapshot:
        with self._session_factory() as session:
            event_rows = session.execute(
                select(EventRow, ArticleRow).join(
                    ArticleRow, EventRow.article_id == ArticleRow.article_id
                )
            ).all()
            events = tuple(_event_read_model(event, article) for event, article in event_rows)
            gti_records = tuple(_gti(row) for row in session.scalars(select(GTIRecordRow)).all())
            market_observations = tuple(
                _market_observation(row)
                for row in session.scalars(select(MarketObservationRow)).all()
            )
            predictions = tuple(
                _prediction(row) for row in session.scalars(select(PredictionRow)).all()
            )
            asset_mappings = tuple(
                AssetMappingReadModel(
                    region=row.region,
                    instrument=row.instrument,
                    asset_class=row.asset_class,
                    display_name=row.display_name,
                )
                for row in session.scalars(select(AssetMappingRow)).all()
            )
            job_runs = tuple(_job_run(row) for row in session.scalars(select(JobRunRow)).all())

        candidates: list[datetime] = [
            event.occurred_at for event in events if event.occurred_at is not None
        ]
        candidates.extend(record.calculated_at for record in gti_records)
        candidates.extend(record.timestamp for record in market_observations)
        candidates.extend(record.timestamp for record in predictions)
        data_as_of = max(candidates) if candidates else None
        return DashboardSnapshot(
            generated_at=datetime.now(UTC),
            data_as_of=data_as_of,
            events=events,
            gti_records=gti_records,
            market_observations=market_observations,
            predictions=predictions,
            asset_mappings=asset_mappings,
            job_runs=job_runs,
        )


def _add_batch(uow: SqlAlchemyUnitOfWork, batch: PipelineWriteBatch) -> None:
    for raw_article in batch.raw_articles:
        uow.raw_articles.add(raw_article)
    for article in batch.articles:
        uow.articles.add(article)
    for event in batch.events:
        uow.events.add(event)
    for nlp_result in batch.nlp_results:
        uow.nlp_results.add(nlp_result)
    for cluster in batch.clusters:
        uow.narrative_clusters.add(cluster)
    for assignment in batch.cluster_assignments:
        uow.cluster_assignments.add(assignment)
    for gti_record in batch.gti_records:
        uow.gti_records.add(gti_record)
    for observation in batch.market_observations:
        uow.market_observations.add(observation)
    for feature_vector in batch.feature_vectors:
        uow.feature_vectors.add(feature_vector)
    for prediction in batch.predictions:
        uow.predictions.add(prediction)
    for mapping in batch.asset_mappings:
        uow.asset_mappings.add(mapping)
    for quarantine in batch.quarantined_articles:
        uow._session.add(
            QuarantinedArticleRow(
                title=quarantine.title,
                summary=quarantine.summary,
                url=quarantine.url,
                provider_article_id=quarantine.provider_article_id,
                published_at=quarantine.published_at,
                reason=quarantine.reason,
                quarantined_at=quarantine.quarantined_at,
            )
        )
    for progress in batch.ingestion_progress:
        progress_row = uow._session.scalar(
            select(IngestionProgressRow).where(
                IngestionProgressRow.provider == progress.provider,
                IngestionProgressRow.start_day == progress.start_day,
                IngestionProgressRow.end_day == progress.end_day,
            )
        )
        if progress_row is None:
            uow._session.add(
                IngestionProgressRow(
                    provider=progress.provider,
                    start_day=progress.start_day,
                    end_day=progress.end_day,
                    completed_day=progress.completed_day,
                    active_day=progress.active_day,
                    cursor=progress.cursor,
                )
            )
        else:
            progress_day = progress.completed_day or progress.start_day - timedelta(days=1)
            stored_day = progress_row.completed_day or progress_row.start_day - timedelta(days=1)
            if progress_day >= stored_day:
                progress_row.completed_day = progress.completed_day
                progress_row.active_day = progress.active_day
                progress_row.cursor = progress.cursor

    for checkpoint in batch.provider_checkpoints:
        checkpoint_row = uow._session.scalar(
            select(ProviderCheckpointRow).where(
                ProviderCheckpointRow.provider == checkpoint.provider
            )
        )
        if checkpoint_row is None:
            uow._session.add(
                ProviderCheckpointRow(
                    provider=checkpoint.provider,
                    last_success_at=checkpoint.last_success_at,
                    window_start=checkpoint.window_start,
                    window_end=checkpoint.window_end,
                    cursor=checkpoint.cursor,
                )
            )
        else:
            new_checkpoint = checkpoint.last_success_at
            stored_checkpoint = checkpoint_row.last_success_at
            if (
                new_checkpoint is not None
                and (stored_checkpoint is None or new_checkpoint >= stored_checkpoint)
            ) or (new_checkpoint is None and stored_checkpoint is None):
                checkpoint_row.last_success_at = checkpoint.last_success_at
                checkpoint_row.window_start = checkpoint.window_start
                checkpoint_row.window_end = checkpoint.window_end
                checkpoint_row.cursor = checkpoint.cursor


def _raw_article_row(article: RawArticle) -> RawArticleRow:
    return RawArticleRow(**article.model_dump())


def _raw_article(row: RawArticleRow) -> RawArticle:
    return RawArticle(
        source=row.source,
        provider_article_id=row.provider_article_id,
        url=row.url,
        title=row.title,
        content=row.content,
        published_at=row.published_at,
        fetched_at=row.fetched_at,
    )


def _article_row(article: NormalizedArticle) -> ArticleRow:
    return ArticleRow(**article.model_dump())


def _article(row: ArticleRow) -> NormalizedArticle:
    return NormalizedArticle(
        title=row.title,
        summary=row.summary,
        source=row.source,
        source_weight=row.source_weight,
        published_at=row.published_at,
        url=row.url,
        provider_article_id=row.provider_article_id,
        language=row.language,
        content_hash=row.content_hash,
    )


def _event_read_model(event: EventRow, article: ArticleRow) -> EventReadModel:
    return EventReadModel(
        event_id=event.event_id,
        event_type=event.event_type,
        title=article.title,
        summary=article.summary or None,
        region=event.region,
        country_code=event.country_code,
        occurred_at=article.published_at,
        severity=event.severity,
    )


def _nlp_row(result: NLPResult) -> NLPResultRow:
    return NLPResultRow(**result.model_dump())


def _nlp(row: NLPResultRow) -> NLPResult:
    return NLPResult(
        article_id=row.article_id,
        sentiment=row.sentiment,
        stress_score=row.stress_score,
        classifier_confidence=row.classifier_confidence,
        model_versions=row.model_versions,
    )


def _cluster_assignment_row(assignment: ClusterAssignment) -> ClusterAssignmentRow:
    return ClusterAssignmentRow(**assignment.model_dump())


def _cluster_assignment(row: ClusterAssignmentRow) -> ClusterAssignment:
    return ClusterAssignment(
        article_id=row.article_id,
        cluster_id=row.cluster_id,
        assigned_at=row.assigned_at,
        confidence=row.confidence,
    )


def _narrative_cluster_row(cluster: NarrativeCluster) -> NarrativeClusterRow:
    return NarrativeClusterRow(**cluster.model_dump())


def _narrative_cluster(row: NarrativeClusterRow) -> NarrativeCluster:
    return NarrativeCluster(**{key: getattr(row, key) for key in NarrativeCluster.model_fields})


def _gti_row(record: GTIRecord) -> GTIRecordRow:
    return GTIRecordRow(**record.model_dump())


def _gti(row: GTIRecordRow) -> GTIRecord:
    return GTIRecord(
        day=row.day,
        scope=row.scope,
        region=row.region,
        status=row.status,
        score=row.score,
        components=row.components,
        formula_version=row.formula_version,
        calculated_at=row.calculated_at,
    )


def _market_observation_row(record: MarketObservation) -> MarketObservationRow:
    return MarketObservationRow(**record.model_dump())


def _market_observation(row: MarketObservationRow) -> MarketObservation:
    return MarketObservation(**{key: getattr(row, key) for key in MarketObservation.model_fields})


def _feature_vector_row(vector: FeatureVector) -> FeatureVectorRow:
    return FeatureVectorRow(**vector.model_dump())


def _feature_vector(row: FeatureVectorRow) -> FeatureVector:
    return FeatureVector(**{key: getattr(row, key) for key in FeatureVector.model_fields})


def _prediction_row(prediction: Prediction) -> PredictionRow:
    return PredictionRow(**prediction.model_dump())


def _prediction(row: PredictionRow) -> Prediction:
    return Prediction(**{key: getattr(row, key) for key in Prediction.model_fields})


def _asset_mapping_row(mapping: RegionAssetMapping) -> AssetMappingRow:
    return AssetMappingRow(**mapping.model_dump())


def _asset_mapping(row: AssetMappingRow) -> RegionAssetMapping:
    return RegionAssetMapping(
        region=row.region,
        instrument=row.instrument,
        asset_class=row.asset_class,
        display_name=row.display_name,
    )


def _job_run_row(job: JobRun) -> JobRunRow:
    values = job.model_dump()
    values["errors"] = [error.model_dump() for error in job.errors]
    return JobRunRow(**values)


def _job_run(row: JobRunRow) -> JobRun:
    return JobRun(
        job_name=row.job_name,
        status=row.status,
        started_at=row.started_at,
        finished_at=row.finished_at,
        records_processed=row.records_processed,
        error_count=row.error_count,
        errors=tuple(SanitizedError.model_validate(error) for error in row.errors),
        error_summary=row.error_summary,
    )
