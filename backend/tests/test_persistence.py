from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from geotrade.db.engine import make_engine
from geotrade.db.repositories import SqlAlchemyStore
from geotrade.db.tables import ArticleRow, Base, EventRow, JobRunRow, RawArticleRow
from geotrade.domain import (
    Event,
    IngestionProgress,
    JobRun,
    NormalizedArticle,
    PipelineWriteBatch,
    ProviderCheckpoint,
    QuarantinedArticleRecord,
    RawArticle,
    RegionAssetMapping,
    StageResult,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def store():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    yield SqlAlchemyStore(sessionmaker(engine, expire_on_commit=False)), engine
    engine.dispose()


def _article(**changes) -> NormalizedArticle:
    values = {
        "title": "Demo article",
        "summary": "Demo-only fixture.",
        "source": "demo",
        "source_weight": 0.5,
        "published_at": NOW,
        "url": "https://example.test/demo",
        "language": "en",
        "content_hash": "demo-hash",
    }
    return NormalizedArticle(**(values | changes))


def test_invalid_batch_rolls_back_all_staged_rows(store):
    repository, engine = store
    batch = PipelineWriteBatch(
        raw_articles=(RawArticle(source="demo", url="https://example.test/raw", fetched_at=NOW),),
        articles=(_article(),),
        events=(
            Event(
                article_id=999,
                event_type="DEMO_EVENT",
                region="DEMO_REGION",
                severity=0.5,
                confidence=0.5,
            ),
        ),
    )

    with pytest.raises(IntegrityError):
        repository.write_batch(batch)

    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(RawArticleRow)) == 0
        assert session.scalar(select(func.count()).select_from(ArticleRow)) == 0
        assert session.scalar(select(func.count()).select_from(EventRow)) == 0


def test_valid_batch_commits_before_dashboard_snapshot_is_loaded(store):
    repository, _engine = store
    batch = PipelineWriteBatch(
        articles=(_article(),),
        asset_mappings=(
            RegionAssetMapping(
                region="DEMO_REGION",
                instrument="DEMO_ASSET",
                asset_class="DEMO_CLASS",
                display_name="Demo asset",
            ),
        ),
        events=(
            Event(
                article_id=1,
                event_type="DEMO_EVENT",
                region="DEMO_REGION",
                severity=0.5,
                confidence=0.5,
            ),
        ),
    )

    repository.write_batch(batch)
    snapshot = repository.load_dashboard_snapshot()

    assert len(snapshot.events) == 1
    assert snapshot.events[0].title == "Demo article"
    assert snapshot.events[0].event_type == "DEMO_EVENT"
    assert snapshot.asset_mappings[0].instrument == "DEMO_ASSET"


def test_job_and_stage_results_persist_sanitized_error_counts(store):
    repository, _engine = store
    job_id = repository.start_job_run(JobRun(job_name="demo-job", status="RUNNING", started_at=NOW))
    stage = StageResult(
        stage_name="demo-stage",
        status="PARTIAL",
        started_at=NOW,
        finished_at=NOW,
        error_count=2,
        errors=({"code": "DEMO", "message": "Demo stage warning."},),
    )
    completed = JobRun(
        job_name="demo-job",
        status="PARTIAL",
        started_at=NOW,
        finished_at=NOW,
        records_processed=1,
        error_count=2,
        errors=({"code": "DEMO", "message": "Demo stage warning."},),
    )

    repository.finish_job_run(job_id, completed, (stage,))
    snapshot = repository.load_dashboard_snapshot()

    assert snapshot.job_runs[0].status.value == "PARTIAL"
    assert snapshot.job_runs[0].error_count == 2
    assert snapshot.job_runs[0].errors[0].message == "Demo stage warning."


def test_pipeline_batch_and_terminal_job_status_share_one_transaction(store):
    repository, engine = store
    job_id = repository.start_job_run(JobRun(job_name="demo-job", status="RUNNING", started_at=NOW))
    completed = JobRun(
        job_name="demo-job",
        status="SUCCEEDED",
        started_at=NOW,
        finished_at=NOW,
    )
    invalid_batch = PipelineWriteBatch(
        articles=(_article(),),
        events=(
            Event(
                article_id=999,
                event_type="DEMO_EVENT",
                region="DEMO_REGION",
                severity=0.5,
                confidence=0.5,
            ),
        ),
    )

    with pytest.raises(IntegrityError):
        repository.finish_job_run(job_id, completed, (), invalid_batch)

    with Session(engine) as session:
        stored_job = session.get(JobRunRow, job_id)
        assert stored_job.status.value == "RUNNING"
        assert stored_job.finished_at is None
        assert session.scalar(select(func.count()).select_from(ArticleRow)) == 0


def test_ingestion_repositories_read_staged_persistence_state(store):
    repository, _engine = store
    article = _article()
    start_day = NOW.date()
    end_day = start_day + timedelta(days=1)
    checkpoint = NOW + timedelta(hours=1)
    repository.write_batch(
        PipelineWriteBatch(
            articles=(article,),
            ingestion_progress=(
                IngestionProgress(
                    provider="demo",
                    start_day=start_day,
                    end_day=end_day,
                    completed_day=start_day,
                    active_day=end_day,
                    cursor="next-page",
                ),
            ),
            provider_checkpoints=(
                ProviderCheckpoint(
                    provider="demo",
                    last_success_at=checkpoint,
                    window_start=NOW,
                    window_end=checkpoint,
                    cursor="next-page",
                ),
            ),
            quarantined_articles=(
                QuarantinedArticleRecord(
                    title="Bad demo article",
                    summary="",
                    url=None,
                    provider_article_id="demo-quarantine",
                    published_at=None,
                    reason="Demo fixture rejected.",
                    quarantined_at=NOW,
                ),
            ),
        )
    )

    assert repository.find_by_url(article.url).title == article.title
    assert repository.find_by_source_provider_id("demo", "missing") is None
    assert repository.find_by_content_hash("demo-hash", NOW, NOW) == [article]
    progress = repository.get_progress("demo", start_day, end_day)
    assert progress is not None
    assert progress.completed_day == start_day
    assert progress.active_day == end_day
    assert progress.cursor == "next-page"
    assert repository.get_last_success("demo") == checkpoint
    stored_checkpoint = repository.get_checkpoint("demo")
    assert stored_checkpoint is not None
    assert stored_checkpoint.window_start == NOW
    assert stored_checkpoint.cursor == "next-page"
