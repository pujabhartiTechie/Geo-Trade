from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from geotrade.db.engine import make_engine
from geotrade.db.tables import (
    ArticleRow,
    Base,
    EventRow,
    GTIRecordRow,
    MarketObservationRow,
    PredictionRow,
)

NOON_UTC = datetime(2026, 1, 5, 12, tzinfo=UTC)


@pytest.fixture
def session():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as open_session:
        yield open_session
    engine.dispose()


def article_row(**changes) -> ArticleRow:
    fields = dict(
        title="Talks resume",
        summary="",
        source="demo",
        source_weight=0.8,
        published_at=NOON_UTC,
        url="https://example.com/a",
        language="en",
        content_hash="abc",
    )
    return ArticleRow(**(fields | changes))


def gti_row(**changes) -> GTIRecordRow:
    fields = dict(
        day=date(2026, 1, 5),
        scope="GLOBAL",
        region="GLOBAL",
        status="OK",
        score=10,
        components={},
        formula_version="v1",
        calculated_at=NOON_UTC,
    )
    return GTIRecordRow(**(fields | changes))


def prediction_row(**changes) -> PredictionRow:
    fields = dict(
        instrument="GOLD",
        region="GLOBAL",
        timestamp=NOON_UTC,
        horizon="1D",
        volatility_risk=0.3,
        bias="NEUTRAL",
        risk_regime="LOW",
        confidence=0.6,
        model_version="m1",
        feature_version="f1",
    )
    return PredictionRow(**(fields | changes))


def assert_rejected(session: Session, *rows) -> None:
    session.add_all(rows)
    with pytest.raises(IntegrityError):
        session.commit()


def test_all_core_tables_exist(session):
    assert set(inspect(session.get_bind()).get_table_names()) == {
        "articles",
        "raw_articles",
        "events",
        "nlp_results",
        "narrative_clusters",
        "cluster_assignments",
        "gti_records",
        "market_observations",
        "feature_vectors",
        "predictions",
        "job_runs",
        "stage_results",
        "region_asset_mappings",
        "quarantined_articles",
        "ingestion_progress",
        "provider_checkpoints",
    }


def test_timestamp_is_read_back_in_utc(session):
    india = timezone(timedelta(hours=5, minutes=30))
    session.add(article_row(published_at=datetime(2026, 1, 5, 17, 30, tzinfo=india)))
    session.commit()
    session.expire_all()
    stored = session.scalars(select(ArticleRow)).one().published_at
    assert stored.isoformat() == "2026-01-05T12:00:00+00:00"


def test_duplicate_url_is_rejected(session):
    assert_rejected(session, article_row(), article_row(title="Copy"))


def test_duplicate_provider_id_from_same_source_is_rejected(session):
    first = article_row(url=None, provider_article_id="42")
    second = article_row(url=None, provider_article_id="42")
    assert_rejected(session, first, second)


def test_event_for_missing_article_is_rejected(session):
    event = EventRow(
        article_id=999,
        event_type="SANCTIONS",
        region="EUROPE",
        entities=[],
        severity=0.5,
        confidence=0.9,
    )
    assert_rejected(session, event)


def test_duplicate_global_gti_for_a_day_is_rejected(session):
    assert_rejected(session, gti_row(), gti_row(score=20))


def test_gti_no_data_with_a_score_is_rejected(session):
    assert_rejected(session, gti_row(status="NO_DATA", score=0))


def test_duplicate_market_observation_is_rejected(session):
    rows = [
        MarketObservationRow(instrument="GOLD", timestamp=NOON_UTC, close=price)
        for price in (100, 101)
    ]
    assert_rejected(session, *rows)


def test_prediction_from_new_model_is_kept_beside_the_old_one(session):
    session.add_all([prediction_row(), prediction_row(model_version="m2")])
    session.commit()
    assert len(session.scalars(select(PredictionRow)).all()) == 2


def test_repeating_the_same_prediction_is_rejected(session):
    assert_rejected(session, prediction_row(), prediction_row())
