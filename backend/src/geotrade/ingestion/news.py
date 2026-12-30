"""Incremental and resumable news ingestion."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as datetime_time
from email.utils import parsedate_to_datetime

import httpx

from geotrade.domain import IngestionProgress, JobStatus, ProviderCheckpoint
from geotrade.ingestion.adapters import ProviderRequestError
from geotrade.ingestion.ports import NewsPage, NewsRepository, NewsSourceAdapter
from geotrade.ingestion.settings import NewsIngestionSettings
from geotrade.preprocessing.deduplication import DuplicateDetector
from geotrade.preprocessing.normalizer import ArticleNormalizer, NormalizationError


@dataclass(frozen=True)
class IngestionResult:
    accepted: int = 0
    duplicate: int = 0
    rejected: int = 0
    status: JobStatus = JobStatus.SUCCEEDED
    error_summary: str | None = None
    resume_cursor: str | None = None
    resume_date: date | None = None
    warnings: tuple[str, ...] = ()


class _WindowFailure(RuntimeError):
    def __init__(
        self,
        cause: Exception,
        accepted: int,
        duplicate: int,
        rejected: int,
        cursor: str | None,
        warnings: tuple[str, ...],
    ):
        super().__init__(str(cause))
        self.accepted = accepted
        self.duplicate = duplicate
        self.rejected = rejected
        self.cursor = cursor
        self.warnings = warnings


class NewsIngestionService:
    def __init__(
        self,
        adapter: NewsSourceAdapter,
        repository: NewsRepository,
        settings: NewsIngestionSettings | None = None,
        *,
        normalizer: ArticleNormalizer | None = None,
        duplicate_detector: DuplicateDetector | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.adapter = adapter
        self.repository = repository
        self.settings = settings or NewsIngestionSettings()
        self.normalizer = normalizer or ArticleNormalizer()
        self.duplicate_detector = duplicate_detector or DuplicateDetector()
        self.sleep = sleep
        self.now = now

    def _retry_after_seconds(self, value: str | None) -> float | None:
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_at.tzinfo is None:
                return None
            return max(0.0, (retry_at.astimezone(UTC) - self.now().astimezone(UTC)).total_seconds())

    def _fetch_page(self, since: datetime, until: datetime, cursor: str | None) -> NewsPage:
        for attempt in range(self.settings.retries + 1):
            failure: Exception
            try:
                return self.adapter.fetch_since(
                    since,
                    until,
                    timeout=self.settings.timeout,
                    cursor=cursor,
                )
            except (httpx.TimeoutException, TimeoutError) as exc:
                failure = exc
                retry_after = None
                retryable = True
            except ProviderRequestError as exc:
                failure = exc
                retry_after = self._retry_after_seconds(exc.retry_after)
                retryable = (
                    exc.status_code is None or exc.status_code == 429 or exc.status_code >= 500
                )
            if not retryable or attempt >= self.settings.retries:
                raise failure
            delay = retry_after
            if delay is None:
                delay = min(
                    self.settings.backoff_seconds * (2**attempt),
                    self.settings.max_backoff_seconds,
                )
            self.sleep(delay)
        raise RuntimeError("unreachable retry state")

    def _consume_window(
        self, since: datetime, until: datetime, cursor: str | None = None
    ) -> tuple[int, int, int, str | None, tuple[str, ...]]:
        accepted = duplicate = rejected = 0
        seen_cursors: set[str] = set()
        seen_pages: set[tuple[str, ...]] = set()
        warnings: list[str] = []
        current_cursor = cursor
        while True:
            try:
                page = self._fetch_page(since, until, current_cursor)
            except (httpx.TimeoutException, TimeoutError, ProviderRequestError, ValueError) as exc:
                raise _WindowFailure(
                    exc, accepted, duplicate, rejected, current_cursor, tuple(warnings)
                ) from exc
            page_signature = tuple(
                sorted(
                    repr(sorted((str(key), repr(value)) for key, value in record.items()))
                    for record in page.records
                )
            )
            repeated_full_page = page.next_cursor is not None and page_signature in seen_pages
            if page.warning and page.warning not in warnings:
                warnings.append(page.warning)
            for record in page.records:
                try:
                    article = self.normalizer.normalize(
                        record,
                        source=str(record.get("source") or self.settings.source),
                        source_weight=self.settings.source_weights.get(
                            str(record.get("source") or self.settings.source),
                            self.settings.source_weight,
                        ),
                        language=self.settings.language,
                    )
                except NormalizationError as exc:
                    self.repository.quarantine(exc.quarantined)
                    rejected += 1
                    continue
                if self.duplicate_detector.find_duplicate(article, self.repository):
                    duplicate += 1
                    continue
                self.repository.add_article(article)
                accepted += 1
            if not page.complete:
                error = ValueError(page.warning or "provider marked the page incomplete")
                raise _WindowFailure(
                    error, accepted, duplicate, rejected, current_cursor, tuple(warnings)
                ) from error
            next_cursor = page.next_cursor
            if next_cursor is None:
                return accepted, duplicate, rejected, None, tuple(warnings)
            if repeated_full_page:
                error = ValueError("provider repeated a full page; pagination remains incomplete")
                warning = "Provider repeated a full page; pagination remains incomplete."
                if warning not in warnings:
                    warnings.append(warning)
                raise _WindowFailure(
                    error, accepted, duplicate, rejected, current_cursor, tuple(warnings)
                ) from error
            seen_pages.add(page_signature)
            if next_cursor == current_cursor or next_cursor in seen_cursors:
                error = ValueError(f"provider repeated pagination cursor {next_cursor!r}")
                raise _WindowFailure(
                    error, accepted, duplicate, rejected, current_cursor, tuple(warnings)
                ) from error
            seen_cursors.add(next_cursor)
            current_cursor = next_cursor

    @staticmethod
    def _result(
        accepted: int,
        duplicate: int,
        rejected: int,
        error: str | None = None,
        *,
        cursor: str | None = None,
        resume_date: date | None = None,
        warnings: tuple[str, ...] = (),
    ) -> IngestionResult:
        if error is None:
            status = JobStatus.PARTIAL if rejected else JobStatus.SUCCEEDED
        else:
            status = (
                JobStatus.PARTIAL
                if accepted or duplicate or rejected or cursor is not None
                else JobStatus.FAILED
            )
        return IngestionResult(
            accepted=accepted,
            duplicate=duplicate,
            rejected=rejected,
            status=status,
            error_summary=error,
            resume_cursor=cursor,
            resume_date=resume_date,
            warnings=warnings,
        )

    def ingest_since(
        self, since: datetime, until: datetime, *, cursor: str | None = None
    ) -> IngestionResult:
        if since.tzinfo is None or until.tzinfo is None:
            raise ValueError("ingestion boundaries must include time zones")
        if until < since:
            raise ValueError("until must not be before since")
        try:
            accepted, duplicate, rejected, resume_cursor, warnings = self._consume_window(
                since.astimezone(UTC), until.astimezone(UTC), cursor
            )
        except _WindowFailure as exc:
            return self._result(
                exc.accepted,
                exc.duplicate,
                exc.rejected,
                str(exc),
                cursor=exc.cursor,
                warnings=exc.warnings,
            )
        return self._result(accepted, duplicate, rejected, cursor=resume_cursor, warnings=warnings)

    def ingest_latest(self) -> IngestionResult:
        until = self.now()
        if until.tzinfo is None or until.utcoffset() is None:
            raise ValueError("the current time must include a time zone")
        until = until.astimezone(UTC)
        checkpoint = self.repository.get_checkpoint(self.settings.provider)
        if (
            checkpoint is not None
            and checkpoint.window_start is not None
            and checkpoint.window_end is not None
            and checkpoint.cursor is not None
            and self.settings.resume_incomplete_windows
        ):
            since = checkpoint.window_start
            until = checkpoint.window_end
            cursor = checkpoint.cursor
        elif (
            checkpoint is not None
            and checkpoint.window_start is not None
            and checkpoint.window_end is not None
            and checkpoint.cursor is not None
        ):
            # Start a smaller fresh window rather than repeating a provider
            # cursor that has already failed to advance. Deduplication retains
            # previously committed articles safely.
            since = until - timedelta(hours=self.settings.lookback_hours)
            cursor = None
        elif checkpoint is None or checkpoint.last_success_at is None:
            since = until - timedelta(hours=self.settings.lookback_hours)
            cursor = None
        else:
            last_success = checkpoint.last_success_at
            if last_success.tzinfo is None or last_success.utcoffset() is None:
                raise ValueError("the saved success position must include a time zone")
            since = last_success.astimezone(UTC) - timedelta(hours=1)
            cursor = None
        result = self.ingest_since(since, until, cursor=cursor)
        if result.error_summary is None:
            self.repository.save_checkpoint(
                ProviderCheckpoint(provider=self.settings.provider, last_success_at=until)
            )
        elif result.resume_cursor is not None:
            self.repository.save_checkpoint(
                ProviderCheckpoint(
                    provider=self.settings.provider,
                    last_success_at=checkpoint.last_success_at if checkpoint else None,
                    window_start=since,
                    window_end=until,
                    cursor=result.resume_cursor,
                )
            )
        return result

    def backfill(self, start_day: date, end_day: date) -> IngestionResult:
        if end_day < start_day:
            raise ValueError("end_day must not be before start_day")
        last_day = min(end_day, self.now().astimezone(UTC).date() - timedelta(days=1))
        if last_day < start_day:
            return self._result(0, 0, 0)
        progress = self.repository.get_progress(self.settings.provider, start_day, end_day)
        completed_day = progress.completed_day if progress else None
        if progress is not None and progress.active_day is not None:
            day = progress.active_day
            cursor = progress.cursor
        else:
            day = max(start_day, completed_day + timedelta(days=1)) if completed_day else start_day
            cursor = None
        accepted = duplicate = rejected = 0
        warnings: list[str] = []
        while day <= last_day:
            since = datetime.combine(day, datetime_time.min, tzinfo=UTC)
            until = since + timedelta(days=1)
            try:
                window_counts = self._consume_window(since, until, cursor)
            except _WindowFailure as exc:
                if exc.cursor is not None:
                    self.repository.save_progress(
                        IngestionProgress(
                            provider=self.settings.provider,
                            start_day=start_day,
                            end_day=end_day,
                            completed_day=completed_day,
                            active_day=day,
                            cursor=exc.cursor,
                        )
                    )
                return self._result(
                    accepted + exc.accepted,
                    duplicate + exc.duplicate,
                    rejected + exc.rejected,
                    str(exc),
                    resume_date=day,
                    warnings=tuple(warnings) + exc.warnings,
                )
            accepted += window_counts[0]
            duplicate += window_counts[1]
            rejected += window_counts[2]
            warnings.extend(warning for warning in window_counts[4] if warning not in warnings)
            completed_day = day
            self.repository.save_progress(
                IngestionProgress(
                    provider=self.settings.provider,
                    start_day=start_day,
                    end_day=end_day,
                    completed_day=completed_day,
                )
            )
            day += timedelta(days=1)
            cursor = None
        return self._result(accepted, duplicate, rejected, warnings=tuple(warnings))
