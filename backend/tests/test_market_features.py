from datetime import UTC, date, datetime, timedelta

import pytest

from geotrade.domain import GTIRecord, GTIScope, GTIStatus, MarketObservation
from geotrade.market import build_market_features


def bars(count: int = 30) -> list[MarketObservation]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        MarketObservation(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            open=100.0 + index,
            high=102.0 + index,
            low=99.0 + index,
            close=101.0 + index,
            period_return=0.01 if index else None,
        )
        for index in range(count)
    ]


def gti_record(
    day: date,
    score: float,
    calculated_at: datetime,
    *,
    status: GTIStatus = GTIStatus.OK,
    region: str = "EUROPE",
) -> GTIRecord:
    return GTIRecord(
        day=day,
        scope=GTIScope.REGION,
        region=region,
        status=status,
        score=score if status is GTIStatus.OK else None,
        formula_version="gti-v1",
        calculated_at=calculated_at,
    )


def test_features_are_chronological_and_include_expected_history_fields():
    result = build_market_features(bars())
    assert len(result) == 10
    assert list(result[0].values)[:5] == [
        "return_1",
        "return_5",
        "return_20",
        "realized_volatility_5",
        "realized_volatility_20",
    ]
    assert result[-1].timestamp > result[0].timestamp
    assert result[-1].values["return_1"] == pytest.approx(0.01)
    assert result[-1].values["return_5"] == pytest.approx(1.01**5 - 1.0)
    assert result[-1].values["return_20"] == pytest.approx(1.01**20 - 1.0)
    assert result[-1].values["realized_volatility_5"] == pytest.approx(0.0)
    assert result[-1].values["realized_volatility_20"] == pytest.approx(0.0)
    assert result[-1].values["ohlc_range"] > 0.0
    assert all(value == value for row in result for value in row.values.values())


def test_future_observations_do_not_change_past_features():
    history = bars()
    cutoff = history[24].timestamp
    with_future = build_market_features(history, as_of=cutoff)
    without_future = build_market_features(history[:25])
    assert with_future == without_future
    assert all(row.timestamp <= cutoff for row in with_future)


def test_gti_is_lagged_and_future_calculations_are_excluded():
    history = bars()
    latest_time = history[-1].timestamp
    records = [
        gti_record(date(2026, 1, 28), 12.0, datetime(2026, 1, 28, tzinfo=UTC)),
        gti_record(date(2026, 1, 29), 15.0, datetime(2026, 1, 29, tzinfo=UTC)),
        gti_record(date(2026, 1, 30), 90.0, datetime(2026, 1, 30, tzinfo=UTC)),
    ]
    row = build_market_features(history, gti_records=records)[-1]
    assert row.timestamp == latest_time
    assert row.values["gti_europe_score"] == 15.0
    assert row.values["gti_europe_change_1d"] == 3.0


def test_gti_regions_with_colliding_feature_keys_are_rejected():
    history = bars()
    records = [
        gti_record(
            date(2026, 1, 10),
            12.0,
            datetime(2026, 1, 10, tzinfo=UTC),
            region="MIDDLE-EAST",
        ),
        gti_record(
            date(2026, 1, 11),
            14.0,
            datetime(2026, 1, 11, tzinfo=UTC),
            region="MIDDLE EAST",
        ),
    ]
    with pytest.raises(ValueError, match="share a feature key"):
        build_market_features(history, gti_records=records)


def test_duplicate_timestamps_and_nonpositive_price_without_return_are_rejected():
    history = bars()
    with pytest.raises(ValueError, match="duplicate observation"):
        build_market_features(history + [history[-1]])

    invalid = bars()
    invalid[20] = MarketObservation(
        instrument="GOLD",
        timestamp=invalid[20].timestamp,
        close=0.0,
        period_return=None,
    )
    with pytest.raises(ValueError, match="period_return is required"):
        build_market_features(invalid)


def test_naive_as_of_timestamp_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        build_market_features(bars(), as_of=datetime(2026, 1, 1))
