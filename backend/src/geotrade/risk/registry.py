"""Exact-version prediction-model registry with optional persistent storage."""

from __future__ import annotations

from typing import Protocol

from geotrade._json_storage import ArtifactNotFoundError, IncompatibleArtifactError
from geotrade.risk.models import LightGBMPredictionModel, PredictionModel


class PredictionModelStore(Protocol):
    def save(self, model: LightGBMPredictionModel) -> object: ...

    def load(
        self,
        model_version: str,
        *,
        expected_feature_version: str | None = None,
        expected_schema_version: str | None = None,
        expected_horizon: str | None = None,
    ) -> LightGBMPredictionModel: ...


class PredictionModelRegistry:
    """Resolve exact model versions; no implicit fallback or replacement occurs."""

    def __init__(self, store: PredictionModelStore | None = None) -> None:
        self.store = store
        self._models: dict[str, PredictionModel] = {}

    def register(self, model: PredictionModel) -> PredictionModel:
        metadata = model.metadata
        if metadata.model_version in self._models:
            raise ValueError(f"model version already registered: {metadata.model_version}")
        if self.store is not None:
            if not isinstance(model, LightGBMPredictionModel):
                raise TypeError("persistent registry supports LightGBM models only")
            self.store.save(model)
        self._models[metadata.model_version] = model
        return model

    def get(
        self,
        model_version: str,
        *,
        expected_feature_version: str | None = None,
        expected_schema_version: str | None = None,
        expected_horizon: str | None = None,
    ) -> PredictionModel:
        """Get precisely the requested model version, restoring it when needed."""
        model = self._models.get(model_version)
        if model is None:
            if self.store is None:
                raise ArtifactNotFoundError(f"unknown model version: {model_version}")
            model = self.store.load(
                model_version,
                expected_feature_version=expected_feature_version,
                expected_schema_version=expected_schema_version,
                expected_horizon=expected_horizon,
            )
            self._models[model_version] = model

        metadata = model.metadata
        for expected, actual, name in (
            (expected_feature_version, metadata.feature_version, "feature version"),
            (expected_schema_version, metadata.feature_schema_version, "schema version"),
            (expected_horizon, metadata.horizon, "prediction horizon"),
        ):
            if expected is not None and expected != actual:
                raise IncompatibleArtifactError(
                    f"model {name} does not match the requested value"
                )
        return model

    @property
    def versions(self) -> tuple[str, ...]:
        """Return loaded versions in deterministic order."""
        return tuple(sorted(self._models))


__all__ = ["PredictionModelRegistry", "PredictionModelStore"]
