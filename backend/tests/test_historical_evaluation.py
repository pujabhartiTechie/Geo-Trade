import math
from datetime import UTC, datetime, timedelta

import pytest

from geotrade.domain import MarketObservation
from geotrade.risk.evaluation import evaluate_historical_market_data


def _observations(count: int) -> list[MarketObservation]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    output = []
    close = 100.0
    for index in range(count):
        if index:
            period_return = (
                0.09
                if index % 31 == 0
                else -0.07
                if index % 31 == 1
                else 0.012 * math.sin(index / 4)
            )
            close *= 1.0 + period_return
        else:
            period_return = None
        output.append(
            MarketObservation(
                instrument="GOLD",
                timestamp=start + timedelta(days=index),
                close=close,
                period_return=period_return,
            )
        )
    return output


def test_historical_evaluation_reports_metrics_baseline_classes_and_periods():
    report = evaluate_historical_market_data(
        _observations(240),
        horizon=3,
        gap=3,
        classification_threshold=0.5,
        n_splits=3,
        minimum_train_size=40,
        threshold_lookback=40,
        quantile=0.8,
        minimum_history=20,
    )

    assert report.instrument == "GOLD"
    assert report.horizon == 3
    assert report.matched_sample_count > 100
    assert report.positive_samples + report.negative_samples == report.matched_sample_count
    assert report.positive_rate is not None
    assert report.validation.evaluated_folds > 0
    assert report.validation.mean_brier_score is not None
    assert report.validation.mean_log_loss is not None
    assert report.validation.mean_baseline_brier_score is not None
    assert report.validation.mean_baseline_log_loss is not None
    assert report.validation.estimator_name == "lightgbm.sklearn.LGBMClassifier"
    assert report.evaluation_start is not None and report.evaluation_end is not None
    assert all(fold.model_metrics is not None for fold in report.folds)
    assert all(fold.baseline_metrics is not None for fold in report.folds)


def test_evaluation_requires_a_purge_gap_at_least_the_prediction_horizon():
    with pytest.raises(ValueError, match="at least the forward-label horizon"):
        evaluate_historical_market_data(
            _observations(100),
            horizon=5,
            gap=4,
            classification_threshold=0.5,
            threshold_lookback=30,
            quantile=0.8,
            minimum_history=10,
        )


def test_insufficient_history_returns_no_claimed_metrics():
    report = evaluate_historical_market_data(
        _observations(35),
        horizon=3,
        gap=3,
        classification_threshold=0.5,
        n_splits=3,
        minimum_train_size=20,
        threshold_lookback=30,
        quantile=0.8,
        minimum_history=20,
    )
    assert report.validation.evaluated_folds == 0
    assert report.validation.mean_brier_score is None
    assert report.evaluation_sample_count == 0
    assert report.evaluation_start is None


def test_multiple_instruments_must_be_selected_explicitly():
    observations = _observations(40)
    other_instrument = [
        MarketObservation(
            instrument="OIL",
            timestamp=item.timestamp,
            close=item.close,
            period_return=item.period_return,
        )
        for item in observations
    ]
    with pytest.raises(ValueError, match="exactly one instrument"):
        evaluate_historical_market_data(
            observations + other_instrument,
            horizon=2,
            gap=2,
            classification_threshold=0.5,
            threshold_lookback=30,
            quantile=0.8,
            minimum_history=10,
        )
