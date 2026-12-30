from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from geotrade.market.features import MarketFeatureRow
from geotrade.risk.validation import walk_forward_validate
from geotrade.risk.versioning import ModelMetadata, ModelRegistry, make_model_version


@dataclass(frozen=True)
class ModelStub:
    model_version: str
    feature_version: str


def test_model_version_is_deterministic_and_sensitive_to_training_identity():
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    first = make_model_version(
        algorithm="Logistic Regression",
        feature_version="features-v1",
        training_fingerprint="sha256:data-a",
        training_end=timestamp,
    )
    repeated = make_model_version(
        algorithm="Logistic Regression",
        feature_version="features-v1",
        training_fingerprint="sha256:data-a",
        training_end=timestamp,
    )
    changed = make_model_version(
        algorithm="Logistic Regression",
        feature_version="features-v1",
        training_fingerprint="sha256:data-b",
        training_end=timestamp,
    )
    assert first == repeated
    assert first != changed


def test_registry_activates_only_compatible_model_versions():
    registry: ModelRegistry[ModelStub] = ModelRegistry()
    metadata = ModelMetadata(
        model_version="model-v1",
        feature_version="features-v1",
        algorithm="logistic",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        training_end=datetime(2025, 12, 31, tzinfo=UTC),
        training_samples=100,
    )
    model = ModelStub("model-v1", "features-v1")
    registry.register(model, metadata, activate=True)
    assert registry.get_active("features-v1").artifact is model
    with pytest.raises(KeyError, match="no active model"):
        registry.get_active("features-v2")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(model, metadata)


def test_metadata_performance_requires_an_evaluated_report():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        MarketFeatureRow(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            values={"x": float(index % 4)},
            feature_version="features-v1",
        )
        for index in range(60)
    ]
    report = walk_forward_validate(
        rows,
        [index % 2 for index in range(60)],
        n_splits=2,
        gap=1,
        classification_threshold=0.5,
        minimum_train_size=20,
    )
    metadata = ModelMetadata.from_validation(
        model_version="model-v1",
        feature_version="features-v1",
        algorithm="logistic",
        created_at=rows[-1].timestamp + timedelta(hours=1),
        training_end=rows[-1].timestamp,
        training_samples=60,
        report=report,
    )
    assert metadata.evaluated_folds == report.evaluated_folds
    assert dict(metadata.evaluation_metrics)["mean_brier_score"] == report.mean_brier_score


def test_metadata_cannot_claim_metrics_without_evaluation():
    with pytest.raises(ValueError, match="require at least one"):
        ModelMetadata(
            model_version="model-v1",
            feature_version="features-v1",
            algorithm="logistic",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            training_end=datetime(2025, 12, 31, tzinfo=UTC),
            training_samples=100,
            evaluation_metrics=(("brier", 0.2),),
        )


def test_metadata_creation_cannot_precede_training_end():
    with pytest.raises(ValueError, match="before training_end"):
        ModelMetadata(
            model_version="model-v1",
            feature_version="features-v1",
            algorithm="logistic",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            training_end=datetime(2026, 1, 2, tzinfo=UTC),
            training_samples=100,
        )
