from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from geotrade.domain import (
    Article,
    Event,
    GTIRecord,
    IngestionProgress,
    JobRun,
    MarketObservation,
    ProviderCheckpoint,
)

NOON_UTC = datetime(2026, 1, 5, 12, tzinfo=UTC)


def article(**changes) -> Article:
    fields = dict(
        title="Talks resume",
        source="demo",
        source_weight=0.8,
        published_at=NOON_UTC,
        url="https://example.com/a",
        language="en",
        content_hash="abc",
    )
    return Article(**(fields | changes))


def gti(**changes) -> GTIRecord:
    fields = dict(
        day=date(2026, 1, 5),
        scope="REGION",
        region="EUROPE",
        status="OK",
        score=42.0,
        formula_version="v1",
        calculated_at=NOON_UTC,
    )
    return GTIRecord(**(fields | changes))


def test_article_timestamp_is_converted_to_utc():
    india = timezone(timedelta(hours=5, minutes=30))
    result = article(published_at=datetime(2026, 1, 5, 17, 30, tzinfo=india))
    assert result.published_at.isoformat() == "2026-01-05T12:00:00+00:00"


def test_article_without_time_zone_is_rejected():
    with pytest.raises(ValidationError):
        article(published_at=datetime(2026, 1, 5, 12))


def test_article_may_use_provider_id_instead_of_url():
    assert article(url=None, provider_article_id="42").url is None


def test_article_without_any_identity_is_rejected():
    with pytest.raises(ValidationError, match="url or a provider_article_id"):
        article(url=None)


def test_article_with_blank_title_is_rejected():
    with pytest.raises(ValidationError):
        article(title="   ")


def test_event_without_region_needs_a_reason():
    with pytest.raises(ValidationError, match="exactly one"):
        Event(article_id=1, event_type="SANCTIONS", severity=0.5, confidence=0.9)


@pytest.mark.parametrize("score", [-0.1, 100.1, float("nan")])
def test_gti_score_outside_range_is_rejected(score):
    with pytest.raises(ValidationError):
        gti(score=score)


def test_gti_no_data_differs_from_zero():
    assert gti(score=0).score == 0
    assert gti(status="NO_DATA", score=None).score is None
    with pytest.raises(ValidationError, match="score is required"):
        gti(status="NO_DATA", score=0)


def test_global_gti_must_use_global_region():
    with pytest.raises(ValidationError, match="GLOBAL"):
        gti(scope="GLOBAL")


def test_market_high_below_close_is_rejected():
    with pytest.raises(ValidationError, match="high"):
        MarketObservation(instrument="GOLD", timestamp=NOON_UTC, high=10, close=11)


def test_ingestion_progress_cursor_requires_an_active_day_inside_requested_range():
    progress = IngestionProgress(
        provider="demo",
        start_day=date(2026, 1, 5),
        end_day=date(2026, 1, 7),
        completed_day=date(2026, 1, 5),
        active_day=date(2026, 1, 6),
        cursor="page-2",
    )
    assert progress.active_day == date(2026, 1, 6)
    with pytest.raises(ValidationError, match="cursor requires an active_day"):
        IngestionProgress(
            provider="demo",
            start_day=date(2026, 1, 5),
            end_day=date(2026, 1, 7),
            cursor="page-2",
        )


def test_provider_checkpoint_cursor_requires_an_aware_ordered_window():
    checkpoint = ProviderCheckpoint(
        provider="demo",
        window_start=NOON_UTC,
        window_end=NOON_UTC + timedelta(hours=1),
        cursor="page-2",
    )
    assert checkpoint.window_start == NOON_UTC
    with pytest.raises(ValidationError, match="window_end is before window_start"):
        ProviderCheckpoint(
            provider="demo",
            window_start=NOON_UTC,
            window_end=NOON_UTC - timedelta(hours=1),
        )


def test_finished_job_needs_a_finish_time():
    with pytest.raises(ValidationError, match="finished_at"):
        JobRun(job_name="news", status="SUCCEEDED", started_at=NOON_UTC)
