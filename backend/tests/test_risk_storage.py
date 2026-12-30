import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from geotrade.domain import Bias
from geotrade.market.features import MarketFeatureRow
from geotrade.risk.predictor import fit_risk_model, predict_risk
from geotrade.risk.storage import (
    ArtifactNotFoundError,
    CorruptedArtifactError,
    IncompatibleArtifactError,
    RiskModelStore,
    RiskModelVersionExistsError,
)


def _trained_model():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    features = [
        MarketFeatureRow(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            values={"return": float(index % 7), "stress": float(index % 5)},
            feature_version="features-v1",
        )
        for index in range(60)
    ]
    labels = [index % 2 for index in range(len(features))]
    biases = [
        (Bias.BULLISH, Bias.BEARISH, Bias.NEUTRAL)[index % 3] for index in range(len(features))
    ]
    model = fit_risk_model(
        features,
        labels,
        biases,
        model_version="risk-model-v1",
        feature_version="features-v1",
        trained_at=start + timedelta(days=61),
        minimum_samples=20,
        training_configuration={"horizon": 5},
    )
    inference = MarketFeatureRow(
        instrument="GOLD",
        timestamp=start + timedelta(days=62),
        values=dict(features[-1].values),
        feature_version="features-v1",
    )
    return model, inference


def test_model_round_trips_across_fresh_store_instances_and_predicts(tmp_path):
    model, inference = _trained_model()
    store = RiskModelStore(tmp_path / "artifacts")
    path = store.save(model)

    loaded = RiskModelStore(tmp_path / "artifacts").load_artifact(
        "risk-model-v1",
        expected_feature_version="features-v1",
    )
    before = predict_risk(
        model,
        inference,
        region="GLOBAL",
        horizon="5D",
        low_threshold=0.3,
        high_threshold=0.7,
    )
    after = predict_risk(
        loaded.model,
        inference,
        region="GLOBAL",
        horizon="5D",
        low_threshold=0.3,
        high_threshold=0.7,
    )

    assert path.is_file()
    assert before == after
    assert dict(loaded.metadata.training_configuration)["horizon"] == 5
    assert loaded.metadata.evaluation_metrics == ()


def test_store_requires_the_exact_model_version_and_compatible_features(tmp_path):
    model, _ = _trained_model()
    store = RiskModelStore(tmp_path)
    store.save(model)

    with pytest.raises(ArtifactNotFoundError):
        store.load("some-other-model")
    with pytest.raises(IncompatibleArtifactError, match="feature version"):
        store.load("risk-model-v1", expected_feature_version="features-v2")


def test_corrupted_model_artifact_is_rejected_without_fallback(tmp_path):
    model, _ = _trained_model()
    store = RiskModelStore(tmp_path)
    path = store.save(model)
    path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(CorruptedArtifactError):
        store.load("risk-model-v1")


def test_artifact_detects_payload_tampering(tmp_path):
    model, _ = _trained_model()
    store = RiskModelStore(tmp_path)
    path = store.save(model)
    path.write_text(
        path.read_text(encoding="utf-8").replace("features-v1", "features-v2"),
        encoding="utf-8",
    )

    with pytest.raises(CorruptedArtifactError, match="checksum"):
        store.load("risk-model-v1")


def test_incompatible_scikit_learn_version_is_rejected(tmp_path):
    model, _ = _trained_model()
    store = RiskModelStore(tmp_path)
    path = store.save(model)
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["payload"]["scikit_learn_version"] = "0.0"
    canonical_payload = json.dumps(
        envelope["payload"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    envelope["sha256"] = hashlib.sha256(canonical_payload).hexdigest()
    path.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(IncompatibleArtifactError, match="scikit-learn version"):
        store.load("risk-model-v1")


def test_store_refuses_unsafe_model_versions(tmp_path):
    model, _ = _trained_model()
    unsafe = type(model)(
        volatility_classifier=model.volatility_classifier,
        bias_classifier=model.bias_classifier,
        feature_names=model.feature_names,
        model_version="../outside",
        feature_version=model.feature_version,
        training_samples=model.training_samples,
        training_end=model.training_end,
        trained_at=model.trained_at,
        training_configuration=model.training_configuration,
    )
    with pytest.raises(ValueError, match="safe filename"):
        RiskModelStore(tmp_path).save(unsafe)


def test_store_does_not_overwrite_an_existing_model_version(tmp_path):
    model, _ = _trained_model()
    store = RiskModelStore(tmp_path)
    store.save(model)
    with pytest.raises(RiskModelVersionExistsError, match="already exists"):
        store.save(model)
