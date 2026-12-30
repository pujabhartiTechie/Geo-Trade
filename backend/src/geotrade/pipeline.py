"""Pipeline orchestration contracts; stage implementations belong to integrations."""

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy.exc import SQLAlchemyError

from geotrade.cache import DashboardCache
from geotrade.domain import (
    JobRun,
    JobStatus,
    PipelineWriteBatch,
    SanitizedError,
    StageResult,
    StageStatus,
)
from geotrade.errors import CacheUnavailableError, StorageUnavailableError
from geotrade.repositories import TransactionalStore

logger = logging.getLogger(__name__)


class PipelineStage(Protocol):
    @property
    def name(self) -> str: ...

    def run(self, context: "PipelineContext") -> StageResult: ...


class PipelineContext:
    def __init__(self) -> None:
        self._batches: list[PipelineWriteBatch] = []

    def stage_batch(self, batch: PipelineWriteBatch) -> None:
        self._batches.append(batch)

    def pending_batch(self) -> PipelineWriteBatch:
        fields = PipelineWriteBatch.model_fields
        combined = {
            field_name: tuple(
                record for batch in self._batches for record in getattr(batch, field_name)
            )
            for field_name in fields
        }
        return PipelineWriteBatch(**combined)


class PipelineCoordinator:
    def __init__(
        self,
        store: TransactionalStore,
        cache: DashboardCache,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._store = store
        self._cache = cache
        self._clock = clock

    def run(self, stages: Sequence[PipelineStage], job_name: str = "geotrade-pipeline") -> JobRun:
        started_at = self._clock()
        running_job = JobRun(job_name=job_name, status=JobStatus.RUNNING, started_at=started_at)
        try:
            job_id = self._store.start_job_run(running_job)
        except (SQLAlchemyError, StorageUnavailableError) as exc:
            logger.exception("Could not persist pipeline start")
            raise StorageUnavailableError() from exc

        context = PipelineContext()
        results: list[StageResult] = []
        for stage in stages:
            stage_started_at = self._clock()
            try:
                result = stage.run(context)
                if result.stage_name != stage.name:
                    raise ValueError("stage result name does not match the stage")
            except Exception:
                logger.exception("Pipeline stage failed: %s", stage.name)
                result = StageResult(
                    stage_name=stage.name,
                    status=StageStatus.FAILED,
                    started_at=stage_started_at,
                    finished_at=max(stage_started_at, self._clock()),
                    error_count=1,
                    errors=(
                        SanitizedError(
                            code="STAGE_EXECUTION_FAILED",
                            message="Stage execution failed.",
                        ),
                    ),
                )
            results.append(result)
            if result.status is StageStatus.FAILED:
                break

        status = self._job_status(results)
        records_processed = sum(result.records_processed for result in results)
        errors = tuple(error for result in results for error in result.errors)
        error_count = sum(result.error_count for result in results)
        batch = context.pending_batch() if status is not JobStatus.FAILED else None
        finished_at = max(started_at, self._clock())
        job = JobRun(
            job_name=job_name,
            status=status,
            started_at=started_at,
            finished_at=finished_at,
            records_processed=records_processed,
            error_count=error_count,
            errors=errors,
            error_summary="Pipeline completed with errors." if error_count else None,
        )
        try:
            self._store.finish_job_run(job_id, job, tuple(results), batch)
        except (SQLAlchemyError, StorageUnavailableError):
            logger.exception("Pipeline completion transaction failed")
            failure_finished_at = max(finished_at, self._clock())
            persistence_error = SanitizedError(
                code="RUN_COMMIT_FAILED",
                message="The staged data batch and terminal job status could not be committed.",
            )
            persistence_result = StageResult(
                stage_name="persistence",
                status=StageStatus.FAILED,
                started_at=finished_at,
                finished_at=failure_finished_at,
                error_count=1,
                errors=(persistence_error,),
            )
            job = JobRun(
                job_name=job_name,
                status=JobStatus.FAILED,
                started_at=started_at,
                finished_at=failure_finished_at,
                records_processed=records_processed,
                error_count=error_count + 1,
                errors=errors + (persistence_error,),
                error_summary="Pipeline completed with errors.",
            )
            try:
                self._store.finish_job_run(job_id, job, tuple(results) + (persistence_result,))
            except (SQLAlchemyError, StorageUnavailableError) as retry_exc:
                logger.exception("Could not persist failed pipeline completion")
                raise StorageUnavailableError() from retry_exc

        if job.status is JobStatus.SUCCEEDED:
            try:
                snapshot = self._store.load_dashboard_snapshot()
            except (SQLAlchemyError, StorageUnavailableError):
                logger.exception("Committed pipeline data could not be loaded for cache refresh")
            else:
                try:
                    self._cache.replace_snapshot(snapshot)
                except CacheUnavailableError:
                    logger.exception("Committed pipeline data could not refresh dashboard cache")
        return job

    @staticmethod
    def _job_status(results: Sequence[StageResult]) -> JobStatus:
        if any(result.status is StageStatus.FAILED for result in results):
            return JobStatus.FAILED
        if any(result.status is StageStatus.PARTIAL for result in results):
            return JobStatus.PARTIAL
        return JobStatus.SUCCEEDED


class PipelineScheduler(Protocol):
    """Scheduling seam; cron/queue technology is intentionally not selected here."""

    def trigger(self) -> JobRun: ...


class ManualPipelineScheduler:
    """Explicit trigger adapter for local execution and integration tests."""

    def __init__(
        self, coordinator: PipelineCoordinator, stages: Sequence[PipelineStage], job_name: str
    ) -> None:
        self._coordinator = coordinator
        self._stages = stages
        self._job_name = job_name

    def trigger(self) -> JobRun:
        return self._coordinator.run(self._stages, self._job_name)
