from datetime import UTC, datetime, timedelta

import pytest

from geotrade.domain import Bias, MarketObservation, RiskRegime
from geotrade.market.features import MarketFeatureRow
from geotrade.risk.predictor import (
    fit_risk_model,
    historical_baseline_probability,
    make_bias_labels,
    make_volatility_spike_labels,
    predict_risk,
)


def feature_rows(count: int = 40) -> list[MarketFeatureRow]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        MarketFeatureRow(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            values={
                "lagged_return": float(index % 3),
                "lagged_stress": float(index % 5),
            },
            feature_version="features-v1",
        )
        for index in range(count)
    ]


def test_training_and_inference_produce_prediction_contract():
    rows = feature_rows()
    model = fit_risk_model(
        rows,
        [index % 2 for index in range(len(rows))],
        [Bias.BULLISH if index % 3 == 0 else Bias.BEARISH for index in range(len(rows))],
        model_version="logistic-v1",
        feature_version="features-v1",
        trained_at=rows[-1].timestamp,
        minimum_samples=20,
    )
    prediction = predict_risk(
        model,
        MarketFeatureRow(
            instrument="GOLD",
            timestamp=rows[-1].timestamp + timedelta(days=1),
            values=dict(rows[-1].values),
            feature_version="features-v1",
        ),
        region="GLOBAL",
        horizon="5D",
        low_threshold=0.3,
        high_threshold=0.7,
    )
    assert 0.0 <= prediction.volatility_risk <= 1.0
    assert prediction.risk_regime in {RiskRegime.LOW, RiskRegime.MEDIUM, RiskRegime.HIGH}
    assert prediction.bias in {Bias.BULLISH, Bias.BEARISH}
    assert prediction.model_version == "logistic-v1"
    assert prediction.feature_version == "features-v1"


def test_model_rejects_insufficient_or_single_class_training_data():
    rows = feature_rows(10)
    with pytest.raises(ValueError, match="at least 20"):
        fit_risk_model(
            rows,
            [index % 2 for index in range(10)],
            [Bias.BULLISH if index % 2 else Bias.BEARISH for index in range(10)],
            model_version="m1",
            feature_version="features-v1",
            trained_at=datetime(2026, 3, 1, tzinfo=UTC),
            minimum_samples=20,
        )
    with pytest.raises(ValueError, match="both classes"):
        fit_risk_model(
            feature_rows(),
            [0] * 40,
            [Bias.BULLISH if index % 2 else Bias.BEARISH for index in range(40)],
            model_version="m1",
            feature_version="features-v1",
            trained_at=datetime(2026, 3, 1, tzinfo=UTC),
            minimum_samples=20,
        )


def test_inference_rejects_feature_version_mismatch():
    rows = feature_rows()
    model = fit_risk_model(
        rows,
        [index % 2 for index in range(40)],
        [Bias.BULLISH if index % 2 else Bias.BEARISH for index in range(40)],
        model_version="m1",
        feature_version="features-v1",
        trained_at=datetime(2026, 3, 1, tzinfo=UTC),
        minimum_samples=20,
    )
    incompatible = MarketFeatureRow(
        instrument="GOLD",
        timestamp=rows[-1].timestamp,
        values=dict(rows[-1].values),
        feature_version="features-v2",
    )
    with pytest.raises(ValueError, match="feature version"):
        predict_risk(
            model,
            incompatible,
            region="GLOBAL",
            horizon="1D",
            low_threshold=0.3,
            high_threshold=0.7,
        )


def test_inference_rejects_features_from_the_training_period():
    rows = feature_rows()
    model = fit_risk_model(
        rows,
        [index % 2 for index in range(40)],
        [Bias.BULLISH if index % 2 else Bias.BEARISH for index in range(40)],
        model_version="m1",
        feature_version="features-v1",
        trained_at=datetime(2026, 3, 1, tzinfo=UTC),
        minimum_samples=20,
    )
    with pytest.raises(ValueError, match="after the training period"):
        predict_risk(
            model,
            rows[-1],
            region="GLOBAL",
            horizon="1D",
            low_threshold=0.3,
            high_threshold=0.7,
        )


def test_inference_rejects_features_before_model_was_available():
    rows = feature_rows()
    model = fit_risk_model(
        rows,
        [index % 2 for index in range(40)],
        [Bias.BULLISH if index % 2 else Bias.BEARISH for index in range(40)],
        model_version="m1",
        feature_version="features-v1",
        trained_at=datetime(2026, 3, 1, tzinfo=UTC),
        minimum_samples=20,
    )
    forecast = MarketFeatureRow(
        instrument="GOLD",
        timestamp=datetime(2026, 2, 15, tzinfo=UTC),
        values=dict(rows[-1].values),
        feature_version="features-v1",
    )
    with pytest.raises(ValueError, match="after the model was trained"):
        predict_risk(
            model,
            forecast,
            region="GLOBAL",
            horizon="1D",
            low_threshold=0.3,
            high_threshold=0.7,
        )


def test_training_timestamp_cannot_precede_training_data():
    rows = feature_rows()
    with pytest.raises(ValueError, match="later than trained_at"):
        fit_risk_model(
            rows,
            [index % 2 for index in range(40)],
            [Bias.BULLISH if index % 2 else Bias.BEARISH for index in range(40)],
            model_version="m1",
            feature_version="features-v1",
            trained_at=rows[-2].timestamp,
            minimum_samples=20,
        )


def test_historical_baseline_is_smoothed_and_validated():
    assert historical_baseline_probability([0, 0, 1]) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="at least one"):
        historical_baseline_probability([])


def test_forward_labels_use_configured_horizon_and_past_only_threshold():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    returns = [None] + [0.01 if index % 2 else -0.01 for index in range(1, 80)]
    returns[56] = 0.4
    returns[57] = -0.4
    observations = [
        MarketObservation(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            close=100 + index,
            period_return=returns[index],
        )
        for index in range(len(returns))
    ]
    volatility = make_volatility_spike_labels(
        observations,
        horizon=2,
        threshold_lookback=20,
        quantile=0.9,
        minimum_history=10,
    )
    direction = make_bias_labels(observations, horizon=2, neutral_band=0.0)
    assert volatility[("GOLD", observations[55].timestamp)] == 1
    assert direction[("GOLD", observations[55].timestamp)] is Bias.BEARISH
