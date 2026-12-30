"""In-memory model metadata and version selection; no persistence is implied."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Generic, Protocol, TypeVar

from geotrade.risk.validation import ValidationReport


class VersionedModel(Protocol):
    model_version: str
    feature_version: str


ArtifactT = TypeVar("ArtifactT", bound=VersionedModel)


@dataclass(frozen=True)
class ModelMetadata:
    model_version: str
    feature_version: str
    algorithm: str
    created_at: datetime
    training_end: datetime
    training_samples: int
    evaluation_metrics: tuple[tuple[str, float], ...] = ()
    evaluated_folds: int = 0
    training_configuration: tuple[
        tuple[str, str | int | float | bool | None], ...
    ] = ()

    def __post_init__(self) -> None:
        if not self.model_version.strip() or not self.feature_version.strip():
            raise ValueError("model and feature versions must not be blank")
        if not self.algorithm.strip():
            raise ValueError("algorithm must not be blank")
        for name, timestamp in (
            ("created_at", self.created_at),
            ("training_end", self.training_end),
        ):
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")
        if self.created_at.astimezone(UTC) < self.training_end.astimezone(UTC):
            raise ValueError("created_at cannot be before training_end")
        if self.training_samples < 1:
            raise ValueError("training_samples must be positive")
        if self.evaluated_folds < 0:
            raise ValueError("evaluated_folds cannot be negative")
        if self.evaluated_folds == 0 and self.evaluation_metrics:
            raise ValueError("evaluation metrics require at least one evaluated fold")
        if any(not name or not _is_finite(value) for name, value in self.evaluation_metrics):
            raise ValueError("evaluation metrics must have names and finite values")
        if any(
            not name
            or not isinstance(value, (str, int, float, bool, type(None)))
            or (isinstance(value, float) and not _is_finite(value))
            for name, value in self.training_configuration
        ):
            raise ValueError("training configuration must contain named finite scalar values")

    @classmethod
    def from_validation(
        cls,
        *,
        model_version: str,
        feature_version: str,
        algorithm: str,
        created_at: datetime,
        training_end: datetime,
        training_samples: int,
        report: ValidationReport,
    ) -> ModelMetadata:
        if report.evaluated_folds < 1:
            raise ValueError("cannot record performance without evaluated folds")
        metric_values = (
            ("mean_brier_score", report.mean_brier_score),
            ("mean_log_loss", report.mean_log_loss),
            ("mean_pr_auc", report.mean_pr_auc),
        )
        metrics = tuple(
            (name, value) for name, value in metric_values if value is not None
        )
        return cls(
            model_version=model_version,
            feature_version=feature_version,
            algorithm=algorithm,
            created_at=created_at,
            training_end=training_end,
            training_samples=training_samples,
            evaluation_metrics=metrics,
            evaluated_folds=report.evaluated_folds,
        )


@dataclass(frozen=True)
class VersionedArtifact(Generic[ArtifactT]):
    metadata: ModelMetadata
    artifact: ArtifactT


def _is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def make_model_version(
    *,
    algorithm: str,
    feature_version: str,
    training_fingerprint: str,
    training_end: datetime,
) -> str:
    """Create a deterministic ID from an explicit data fingerprint and cutoff."""
    if not algorithm.strip() or not feature_version.strip() or not training_fingerprint.strip():
        raise ValueError("algorithm, feature_version, and training_fingerprint are required")
    if training_end.tzinfo is None or training_end.utcoffset() is None:
        raise ValueError("training_end must be timezone-aware")
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", algorithm).strip("-").lower()
    digest = hashlib.sha256(
        f"{algorithm}|{feature_version}|{training_fingerprint}|"
        f"{training_end.astimezone(UTC).isoformat()}".encode()
    ).hexdigest()[:12]
    return f"{normalized}-{training_end.astimezone(UTC):%Y%m%d}-{digest}"


class ModelRegistry(Generic[ArtifactT]):
    """Process-local registry; applications must persist artifacts separately."""

    def __init__(self) -> None:
        self._artifacts: dict[str, VersionedArtifact[ArtifactT]] = {}
        self._active_by_feature: dict[str, str] = {}

    def register(
        self,
        artifact: ArtifactT,
        metadata: ModelMetadata,
        *,
        activate: bool = False,
    ) -> VersionedArtifact[ArtifactT]:
        if artifact.model_version != metadata.model_version:
            raise ValueError("artifact model_version does not match metadata")
        if artifact.feature_version != metadata.feature_version:
            raise ValueError("artifact feature_version does not match metadata")
        if metadata.model_version in self._artifacts:
            raise ValueError(f"model version already registered: {metadata.model_version}")
        versioned = VersionedArtifact(metadata=metadata, artifact=artifact)
        self._artifacts[metadata.model_version] = versioned
        if activate:
            self._active_by_feature[metadata.feature_version] = metadata.model_version
        return versioned

    def get(self, model_version: str) -> VersionedArtifact[ArtifactT]:
        try:
            return self._artifacts[model_version]
        except KeyError as error:
            raise KeyError(f"unknown model version: {model_version}") from error

    def activate(self, model_version: str) -> None:
        artifact = self.get(model_version)
        self._active_by_feature[artifact.metadata.feature_version] = model_version

    def get_active(self, feature_version: str) -> VersionedArtifact[ArtifactT]:
        try:
            model_version = self._active_by_feature[feature_version]
        except KeyError as error:
            raise KeyError(f"no active model for feature version: {feature_version}") from error
        return self.get(model_version)
