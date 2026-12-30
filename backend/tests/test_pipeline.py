from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy.exc import OperationalError

from geotrade.domain import (
    GTIRecord,
    JobRun,
    JobStatus,
    PipelineWriteBatch,
    SanitizedError,
    StageResult,
    StageStatus,
)
from geotrade.errors import CacheUnavailableError
from geotrade.pipeline import PipelineContext, PipelineCoordinator
from geotrade.read_models import DashboardSnapshot

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.value = NOW

    def __call__(self) -> datetime:
        self.value += timedelta(seconds=1)
        return self.value


class MemoryStore:
    def __init__(self) -> None:
        self.snapshot = DashboardSnapshot(generated_at=NOW, data_as_of=None)
        self.write_calls = 0
        self.jobs: dict[int, JobRun] = {}
        self.stages: dict[int, tuple[StageResult, ...]] = {}
        self.fail_batch = False

    def start_job_run(self, job: JobRun) -> int:
        job_id = len(self.jobs) + 1
        self.jobs[job_id] = job
        return job_id

    def write_batch(self, batch: PipelineWriteBatch) -> None:
        self.write_calls += 1
        if self.fail_batch:
            raise OperationalError("write", {}, RuntimeError("demo storage outage"))
        self.snapshot = self.snapshot.model_copy(
            update={"gti_records": batch.gti_records, "generated_at": NOW}
        )

    def finish_job_run(
        self,
        job_id: int,
        job: JobRun,
        stages: tuple[StageResult, ...],
        batch: PipelineWriteBatch | None = None,
    ) -> None:
        if batch is not None:
            self.write_batch(batch)
        self.jobs[job_id] = job
        self.stages[job_id] = stages

    def load_dashboard_snapshot(self) -> DashboardSnapshot:
        return self.snapshot


class MemoryCache:
    def __init__(self) -> None:
        self.snapshot: DashboardSnapshot | None = None
        self.replace_calls = 0
        self.fail = False

    def get_snapshot(self) -> DashboardSnapshot | None:
        return self.snapshot

    def replace_snapshot(self, snapshot: DashboardSnapshot) -> None:
        if self.fail:
            raise CacheUnavailableError()
        self.snapshot = snapshot
        self.replace_calls += 1


class ConfiguredStage:
    name = "demo-stage"

    def __init__(self, status: StageStatus, score: float = 25) -> None:
        self.status = status
        self.score = score

    def run(self, context: PipelineContext) -> StageResult:
        context.stage_batch(PipelineWriteBatch(gti_records=(_demo_gti(self.score),)))
        errors = (
            (SanitizedError(code="DEMO_STAGE_ERROR", message="Demo stage warning."),)
            if self.status is not StageStatus.SUCCEEDED
            else ()
        )
        return StageResult(
            stage_name=self.name,
            status=self.status,
            started_at=NOW,
            finished_at=NOW + timedelta(seconds=1),
            records_processed=1,
            error_count=len(errors),
            errors=errors,
        )


def _demo_gti(score: float) -> GTIRecord:
    return GTIRecord(
        day=date(2026, 1, 1),
        scope="GLOBAL",
        region="GLOBAL",
        status="OK",
        score=score,
        formula_version="demo-fixture",
        calculated_at=NOW,
    )


@pytest.mark.parametrize(
    ("stage_status", "expected_job_status", "expected_writes", "expected_cache_updates"),
    [
        (StageStatus.SUCCEEDED, JobStatus.SUCCEEDED, 1, 1),
        (StageStatus.PARTIAL, JobStatus.PARTIAL, 1, 0),
        (StageStatus.FAILED, JobStatus.FAILED, 0, 0),
    ],
)
def test_job_status_transitions_and_snapshot_refresh_policy(
    stage_status, expected_job_status, expected_writes, expected_cache_updates
):
    store = MemoryStore()
    cache = MemoryCache()
    coordinator = PipelineCoordinator(store, cache, Clock())

    result = coordinator.run((ConfiguredStage(stage_status),))

    assert result.status is expected_job_status
    assert store.write_calls == expected_writes
    assert cache.replace_calls == expected_cache_updates
    assert store.jobs[1].status is expected_job_status


def test_failed_run_preserves_last_successful_snapshot():
    store = MemoryStore()
    cache = MemoryCache()
    coordinator = PipelineCoordinator(store, cache, Clock())
    coordinator.run((ConfiguredStage(StageStatus.SUCCEEDED, score=25),))
    successful_snapshot = store.snapshot

    result = coordinator.run((ConfiguredStage(StageStatus.FAILED, score=90),))

    assert result.status is JobStatus.FAILED
    assert store.snapshot == successful_snapshot
    assert cache.snapshot == successful_snapshot
    assert store.write_calls == 1


def test_cache_refresh_failure_does_not_fail_committed_pipeline():
    store = MemoryStore()
    cache = MemoryCache()
    cache.fail = True
    coordinator = PipelineCoordinator(store, cache, Clock())

    result = coordinator.run((ConfiguredStage(StageStatus.SUCCEEDED),))

    assert result.status is JobStatus.SUCCEEDED
    assert store.write_calls == 1
    assert cache.snapshot is None


def test_batch_commit_failure_persists_failed_status_without_refreshing_cache():
    store = MemoryStore()
    store.fail_batch = True
    cache = MemoryCache()
    coordinator = PipelineCoordinator(store, cache, Clock())

    result = coordinator.run((ConfiguredStage(StageStatus.SUCCEEDED),))

    assert result.status is JobStatus.FAILED
    assert result.error_count == 1
    assert result.errors[0].code == "RUN_COMMIT_FAILED"
    assert store.jobs[1].status is JobStatus.FAILED
    assert store.stages[1][-1].stage_name == "persistence"
    assert cache.replace_calls == 0
