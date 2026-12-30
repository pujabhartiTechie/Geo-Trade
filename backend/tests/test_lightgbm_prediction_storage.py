import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from geotrade._json_storage import CorruptedArtifactError, IncompatibleArtifactError
from geotrade.domain import Bias, Prediction
from geotrade.market.features import MarketFeatureRow
from geotrade.risk import (
    LightGBMPredictionStore,
    MarketRiskPredictor,
    ModelVersionExistsError,
    PredictionModelRegistry,
    PredictionUnavailable,
    PredictionUnavailableReason,
    RiskRegimeThresholds,
    fit_lightgbm_model,
)


def _predictor(registry):
    return MarketRiskPredictor(
        registry,
        regime_thresholds=RiskRegimeThresholds(low=0.3, high=0.7),
    )


def trained_model():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    features = [
        MarketFeatureRow(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            values={"return_1": float(index % 5) / 100, "stress": float(index % 7)},
            feature_version="market-v1",
            schema_version="schema-v1",
        )
        for index in range(45)
    ]
    model = fit_lightgbm_model(
        features,
        [index % 2 for index in range(45)],
        [(Bias.BEARISH, Bias.NEUTRAL, Bias.BULLISH)[index % 3] for index in range(45)],
        model_version="lightgbm-v1",
        horizon="5D",
        trained_at=start + timedelta(days=46),
        num_boost_round=5,
        num_threads=1,
    )
    inference = MarketFeatureRow(
        instrument="GOLD",
        timestamp=start + timedelta(days=47),
        values=dict(features[-1].values),
        feature_version="market-v1",
        schema_version="schema-v1",
    )
    prediction_time = start + timedelta(days=48)
    return model, inference, prediction_time


def test_lightgbm_training_is_explicit_and_round_trips_after_registry_restart(tmp_path):
    model, feature, prediction_time = trained_model()
    assert type(model.risk_booster).__name__ == "Booster"
    first_registry = PredictionModelRegistry()
    first_registry.register(model)
    before = _predictor(first_registry).predict(
        instrument="GOLD",
        region="GLOBAL",
        prediction_time=prediction_time,
        horizon="5D",
        model_version=model.metadata.model_version,
        feature=feature,
    )

    store = LightGBMPredictionStore(tmp_path / "models")
    store.save(model)
    restarted_registry = PredictionModelRegistry(LightGBMPredictionStore(tmp_path / "models"))
    after = _predictor(restarted_registry).predict(
        instrument="GOLD",
        region="GLOBAL",
        prediction_time=prediction_time,
        horizon="5D",
        model_version=model.metadata.model_version,
        feature=feature,
    )
    assert isinstance(before, Prediction)
    assert after == before
    assert restarted_registry.versions == ("lightgbm-v1",)


def test_lightgbm_artifact_versions_are_immutable_and_horizon_bound(tmp_path):
    model, _feature, _timestamp = trained_model()
    store = LightGBMPredictionStore(tmp_path)
    store.save(model)
    with pytest.raises(ModelVersionExistsError, match="already exists"):
        store.save(model)
    with pytest.raises(IncompatibleArtifactError, match="horizon"):
        store.load(model.metadata.model_version, expected_horizon="20D")


def test_corrupt_lightgbm_artifact_is_rejected_without_fallback(tmp_path):
    model, _feature, _timestamp = trained_model()
    store = LightGBMPredictionStore(tmp_path)
    path = store.save(model)
    path.write_text("{invalid", encoding="utf-8")
    registry = PredictionModelRegistry(store)
    predictor = _predictor(registry)
    result = predictor.predict(
        instrument="GOLD",
        region="GLOBAL",
        prediction_time=datetime(2026, 3, 1, tzinfo=UTC),
        horizon="5D",
        model_version=model.metadata.model_version,
        feature=_feature,
    )
    assert isinstance(result, PredictionUnavailable)
    assert result.reason is PredictionUnavailableReason.INVALID_MODEL


def test_invalid_native_booster_text_is_rejected_after_valid_envelope_checksum(tmp_path):
    model, _feature, _timestamp = trained_model()
    store = LightGBMPredictionStore(tmp_path)
    path = store.save(model)
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["payload"]["risk_model"] = "not a LightGBM booster"
    canonical = json.dumps(
        envelope["payload"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    envelope["sha256"] = hashlib.sha256(canonical).hexdigest()
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(CorruptedArtifactError, match="model text is invalid"):
        store.load(model.metadata.model_version)


def test_future_market_observation_is_not_used_for_prediction():
    model, feature, prediction_time = trained_model()
    registry = PredictionModelRegistry()
    registry.register(model)
    future_feature = MarketFeatureRow(
        instrument=feature.instrument,
        timestamp=prediction_time + timedelta(seconds=1),
        values=feature.values,
        feature_version=feature.feature_version,
        schema_version=feature.schema_version,
    )
    result = _predictor(registry).predict(
        instrument="GOLD",
        region="GLOBAL",
        prediction_time=prediction_time,
        horizon="5D",
        model_version=model.metadata.model_version,
        feature=future_feature,
    )
    assert isinstance(result, PredictionUnavailable)
    assert result.reason is PredictionUnavailableReason.FUTURE_INFORMATION


def test_training_data_must_be_ordered_and_available_before_training_time():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    features = [
        MarketFeatureRow(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            values={"x": float(index)},
            feature_version="f1",
            schema_version="s1",
        )
        for index in range(4)
    ]
    with pytest.raises(ValueError, match="chronological"):
        fit_lightgbm_model(
            [features[0], features[2], features[1], features[3]],
            [0, 1, 0, 1],
            [Bias.BEARISH, Bias.BULLISH, Bias.BEARISH, Bias.BULLISH],
            model_version="bad-order",
            horizon="1D",
            trained_at=start + timedelta(days=10),
            num_boost_round=1,
            num_threads=1,
        )
