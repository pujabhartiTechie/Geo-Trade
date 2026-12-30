from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from geotrade.domain import Bias, MarketObservation, Prediction, RiskRegime
from geotrade.market.features import FeatureBuilder, MarketFeatureRow
from geotrade.risk.models import PredictionModelMetadata
from geotrade.risk.prediction_service import (
    MarketRiskPredictor,
    PredictionUnavailable,
    PredictionUnavailableReason,
    RiskRegimeThresholds,
)
from geotrade.risk.registry import PredictionModelRegistry

AS_OF = datetime(2026, 3, 1, tzinfo=UTC)
TRAINED_AT = datetime(2026, 2, 1, tzinfo=UTC)
FEATURE_TIMESTAMP = datetime(2026, 2, 2, tzinfo=UTC)


def metadata(**changes):
    values = {
        "model_version": "fake-v1",
        "feature_version": "features-v1",
        "feature_schema_version": "schema-v1",
        "feature_names": ("return_1", "stress"),
        "feature_types": ("float64", "float64"),
        "horizon": "5D",
        "training_samples": 24,
        "training_end": datetime(2026, 1, 31, tzinfo=UTC),
        "trained_at": TRAINED_AT,
        "algorithm": "deterministic-test-model",
    }
    values.update(changes)
    return PredictionModelMetadata(**values)


def feature(
    *,
    timestamp: datetime = FEATURE_TIMESTAMP,
    values=None,
    schema_version: str = "schema-v1",
) -> MarketFeatureRow:
    return MarketFeatureRow(
        instrument="GOLD",
        timestamp=timestamp,
        values=values if values is not None else {"return_1": 0.02, "stress": 0.7},
        feature_version="features-v1",
        schema_version=schema_version,
    )


@dataclass(frozen=True)
class FakePredictionModel:
    metadata: PredictionModelMetadata
    risk: float = 0.8
    biases: dict[Bias, float] | None = None

    def predict_risk_probability(self, _features):
        return self.risk

    def predict_bias_probabilities(self, _features):
        return self.biases or {
            Bias.BEARISH: 0.2,
            Bias.NEUTRAL: 0.1,
            Bias.BULLISH: 0.7,
        }


def predictor_for(model):
    registry = PredictionModelRegistry()
    registry.register(model)
    return MarketRiskPredictor(
        registry,
        regime_thresholds=RiskRegimeThresholds(low=0.3, high=0.7),
    )


def predict(predictor, *, feature_row=None, horizon="5D", prediction_time=AS_OF):
    return predictor.predict(
        instrument="GOLD",
        region="GLOBAL",
        prediction_time=prediction_time,
        horizon=horizon,
        model_version="fake-v1",
        feature=feature_row if feature_row is not None else feature(),
    )


def test_injected_model_produces_deterministic_prediction_with_explicit_confidence():
    result = predict(predictor_for(FakePredictionModel(metadata())))
    assert isinstance(result, Prediction)
    assert result.volatility_risk == 0.8
    assert result.bias is Bias.BULLISH
    assert result.risk_regime is RiskRegime.HIGH
    assert result.horizon == "5D"
    assert result.confidence == 0.0
    assert result.model_version == "fake-v1"
    assert result.feature_version == "features-v1"


def test_confidence_is_reported_only_when_metadata_declares_calibration():
    calibrated = metadata(
        probabilities_calibrated=True,
        calibration_method="held-out-isotonic-v1",
    )
    result = predict(predictor_for(FakePredictionModel(calibrated)))
    assert isinstance(result, Prediction)
    assert result.confidence == 0.7


def test_missing_model_and_missing_observations_are_typed_unavailable_results():
    missing_model = MarketRiskPredictor(
        PredictionModelRegistry(),
        regime_thresholds=RiskRegimeThresholds(low=0.3, high=0.7),
    )
    absent = predict(missing_model)
    no_observation = missing_model.predict(
        instrument="GOLD",
        region="GLOBAL",
        prediction_time=AS_OF,
        horizon="5D",
        model_version="none",
        feature=None,
    )
    assert isinstance(absent, PredictionUnavailable)
    assert absent.reason is PredictionUnavailableReason.MISSING_MODEL
    assert no_observation.reason is PredictionUnavailableReason.INSUFFICIENT_OBSERVATIONS


def test_risk_regime_thresholds_must_be_explicit_and_ordered():
    with pytest.raises(ValueError, match="risk thresholds"):
        RiskRegimeThresholds(low=0.7, high=0.3)
    with pytest.raises(ValueError, match="risk thresholds"):
        RiskRegimeThresholds(low=float("nan"), high=0.7)


def test_missing_or_reordered_features_are_unavailable_not_fabricated():
    predictor = predictor_for(FakePredictionModel(metadata()))
    absent = predict(predictor, feature_row=feature(values={"return_1": 0.02}))
    reordered = predict(
        predictor,
        feature_row=feature(values={"stress": 0.7, "return_1": 0.02}),
    )
    assert isinstance(absent, PredictionUnavailable)
    assert absent.reason is PredictionUnavailableReason.MISSING_FEATURES
    assert reordered.reason is PredictionUnavailableReason.INVALID_SCHEMA


def test_horizon_and_schema_mismatches_are_rejected():
    predictor = predictor_for(FakePredictionModel(metadata()))
    wrong_horizon = predict(predictor, horizon="20D")
    wrong_schema = predict(predictor, feature_row=feature(schema_version="schema-v2"))
    assert isinstance(wrong_horizon, PredictionUnavailable)
    assert wrong_horizon.reason is PredictionUnavailableReason.INVALID_SCHEMA
    assert isinstance(wrong_schema, PredictionUnavailable)
    assert wrong_schema.reason is PredictionUnavailableReason.INVALID_SCHEMA


def test_future_observation_is_rejected_at_prediction_time():
    predictor = predictor_for(FakePredictionModel(metadata()))
    result = predict(
        predictor,
        feature_row=feature(timestamp=AS_OF + timedelta(seconds=1)),
    )
    assert isinstance(result, PredictionUnavailable)
    assert result.reason is PredictionUnavailableReason.FUTURE_INFORMATION


def test_invalid_fake_model_output_is_typed_unavailable():
    predictor = predictor_for(FakePredictionModel(metadata(), risk=1.5))
    result = predict(predictor)
    assert isinstance(result, PredictionUnavailable)
    assert result.reason is PredictionUnavailableReason.INVALID_MODEL


def test_registry_retains_exact_versions_and_rejects_overwrite():
    registry = PredictionModelRegistry()
    first = FakePredictionModel(metadata())
    registry.register(first)
    registry.register(FakePredictionModel(metadata(model_version="fake-v2")))
    assert registry.versions == ("fake-v1", "fake-v2")
    assert registry.get("fake-v1") is first
    with pytest.raises(ValueError, match="already registered"):
        registry.register(first)


def test_feature_builder_provides_schema_version_and_ordered_schema():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    observations = [
        MarketObservation(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            close=100.0 + index,
            period_return=0.01 if index else None,
        )
        for index in range(24)
    ]
    builder = FeatureBuilder(feature_version="features-v1", schema_version="schema-v1")
    rows = builder.build(observations)
    schema = builder.schema_for(rows)
    assert rows
    assert all(row.schema_version == "schema-v1" for row in rows)
    assert schema.feature_names == tuple(rows[0].values)
    assert schema.feature_types == ("float64",) * len(schema.feature_names)
