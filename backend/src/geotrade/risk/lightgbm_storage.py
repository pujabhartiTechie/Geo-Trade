"""Immutable, checksummed persistence for LightGBM prediction artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb

from geotrade._json_storage import (
    ArtifactNotFoundError,
    CorruptedArtifactError,
    IncompatibleArtifactError,
    read_json_artifact,
)
from geotrade.domain import Bias
from geotrade.risk.models import LightGBMPredictionModel, PredictionModelMetadata

_ARTIFACT_TYPE = "geotrade.lightgbm-prediction-model"
_FORMAT_VERSION = 1
_VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


class ModelVersionExistsError(FileExistsError):
    """An immutable model version already has a saved artifact."""


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("model timestamps must be timezone-aware")
    return value.astimezone(UTC).isoformat()


def _metadata_to_payload(metadata: PredictionModelMetadata) -> dict[str, Any]:
    return {
        "model_version": metadata.model_version,
        "feature_version": metadata.feature_version,
        "feature_schema_version": metadata.feature_schema_version,
        "feature_names": list(metadata.feature_names),
        "feature_types": list(metadata.feature_types),
        "horizon": metadata.horizon,
        "training_samples": metadata.training_samples,
        "training_end": _timestamp(metadata.training_end),
        "trained_at": _timestamp(metadata.trained_at),
        "algorithm": metadata.algorithm,
        "probabilities_calibrated": metadata.probabilities_calibrated,
        "calibration_method": metadata.calibration_method,
        "training_configuration": [list(item) for item in metadata.training_configuration],
    }


def _read_datetime(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO timestamp")
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return timestamp.astimezone(UTC)


def _metadata_from_payload(value: Any) -> PredictionModelMetadata:
    expected = {
        "model_version",
        "feature_version",
        "feature_schema_version",
        "feature_names",
        "feature_types",
        "horizon",
        "training_samples",
        "training_end",
        "trained_at",
        "algorithm",
        "probabilities_calibrated",
        "calibration_method",
        "training_configuration",
    }
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("prediction model metadata has invalid fields")
    names, types_, config = (
        value["feature_names"],
        value["feature_types"],
        value["training_configuration"],
    )
    if (
        not isinstance(names, list)
        or not all(isinstance(item, str) for item in names)
        or not isinstance(types_, list)
        or not all(isinstance(item, str) for item in types_)
        or not isinstance(config, list)
        or any(not isinstance(item, list) or len(item) != 2 for item in config)
        or type(value["training_samples"]) is not int
        or type(value["probabilities_calibrated"]) is not bool
        or not isinstance(value["model_version"], str)
        or not isinstance(value["feature_version"], str)
        or not isinstance(value["feature_schema_version"], str)
        or not isinstance(value["horizon"], str)
        or not isinstance(value["algorithm"], str)
        or (
            value["calibration_method"] is not None
            and not isinstance(value["calibration_method"], str)
        )
    ):
        raise ValueError("prediction model metadata is malformed")
    return PredictionModelMetadata(
        model_version=value["model_version"],
        feature_version=value["feature_version"],
        feature_schema_version=value["feature_schema_version"],
        feature_names=tuple(names),
        feature_types=tuple(types_),
        horizon=value["horizon"],
        training_samples=value["training_samples"],
        training_end=_read_datetime(value["training_end"], "training_end"),
        trained_at=_read_datetime(value["trained_at"], "trained_at"),
        algorithm=value["algorithm"],
        probabilities_calibrated=value["probabilities_calibrated"],
        calibration_method=value["calibration_method"],
        training_configuration=tuple((item[0], item[1]) for item in config),
    )


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


class LightGBMPredictionStore:
    """Store exact LightGBM model versions as native text in atomic JSON files."""

    def __init__(self, artifact_dir: str | Path) -> None:
        self.artifact_dir = Path(artifact_dir)

    def _path(self, model_version: str) -> Path:
        if not isinstance(model_version, str) or not _VERSION_PATTERN.fullmatch(model_version):
            raise ValueError("model_version must be a safe filename component")
        return self.artifact_dir / f"{model_version}.json"

    def save(self, model: LightGBMPredictionModel) -> Path:
        """Create a version once; never replace an existing model artifact."""
        path = self._path(model.metadata.model_version)
        if model.metadata.algorithm != "lightgbm-booster":
            raise ValueError("only the LightGBM booster algorithm can be persisted")
        if (
            tuple(model.risk_booster.feature_name()) != model.metadata.feature_names  # type: ignore[attr-defined]
            or tuple(model.bias_booster.feature_name()) != model.metadata.feature_names  # type: ignore[attr-defined]
        ):
            raise ValueError("booster features do not match model metadata")
        payload = {
            "lightgbm_version": lgb.__version__,
            "metadata": _metadata_to_payload(model.metadata),
            "bias_classes": [label.value for label in model.bias_classes],
            "risk_model": model.risk_booster.model_to_string(),
            "bias_model": model.bias_booster.model_to_string(),
        }
        encoded = _canonical_json(
            {
                "artifact_type": _ARTIFACT_TYPE,
                "format_version": _FORMAT_VERSION,
                "sha256": hashlib.sha256(_canonical_json(payload)).hexdigest(),
                "payload": payload,
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary_path, path)
            except FileExistsError as error:
                raise ModelVersionExistsError(
                    f"model version already exists: {model.metadata.model_version}"
                ) from error
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return path

    def load(
        self,
        model_version: str,
        *,
        expected_feature_version: str | None = None,
        expected_schema_version: str | None = None,
        expected_horizon: str | None = None,
    ) -> LightGBMPredictionModel:
        """Load only the exact requested version after compatibility checks."""
        path = self._path(model_version)
        payload = read_json_artifact(
            path,
            artifact_type=_ARTIFACT_TYPE,
            format_version=_FORMAT_VERSION,
        )
        try:
            expected_fields = {
                "lightgbm_version",
                "metadata",
                "bias_classes",
                "risk_model",
                "bias_model",
            }
            if not isinstance(payload, dict) or set(payload) != expected_fields:
                raise ValueError("prediction artifact has invalid fields")
            metadata = _metadata_from_payload(payload["metadata"])
            if metadata.model_version != model_version:
                raise ValueError("artifact model version does not match its path")
            if (
                not isinstance(payload["lightgbm_version"], str)
                or not isinstance(payload["risk_model"], str)
                or not isinstance(payload["bias_model"], str)
                or not isinstance(payload["bias_classes"], list)
            ):
                raise ValueError("prediction artifact model data is malformed")
            bias_classes = tuple(Bias(value) for value in payload["bias_classes"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise CorruptedArtifactError("LightGBM prediction artifact is invalid") from error

        for expected, actual, name in (
            (expected_feature_version, metadata.feature_version, "feature version"),
            (expected_schema_version, metadata.feature_schema_version, "schema version"),
            (expected_horizon, metadata.horizon, "prediction horizon"),
        ):
            if expected is not None and expected != actual:
                raise IncompatibleArtifactError(f"model {name} does not match the requested value")
        if payload["lightgbm_version"] != lgb.__version__:
            raise IncompatibleArtifactError("LightGBM version does not match the artifact")
        try:
            risk_booster = lgb.Booster(model_str=payload["risk_model"])
            bias_booster = lgb.Booster(model_str=payload["bias_model"])
        except (TypeError, ValueError, lgb.basic.LightGBMError) as error:
            raise CorruptedArtifactError("LightGBM model text is invalid") from error
        if (
            tuple(risk_booster.feature_name()) != metadata.feature_names  # type: ignore[attr-defined]
            or tuple(bias_booster.feature_name()) != metadata.feature_names  # type: ignore[attr-defined]
        ):
            raise CorruptedArtifactError("booster features do not match model metadata")
        try:
            return LightGBMPredictionModel(
                metadata=metadata,
                risk_booster=risk_booster,
                bias_booster=bias_booster,
                bias_classes=bias_classes,
            )
        except ValueError as error:
            raise CorruptedArtifactError(
                "LightGBM artifact classes or metadata are inconsistent"
            ) from error


__all__ = [
    "ArtifactNotFoundError",
    "CorruptedArtifactError",
    "IncompatibleArtifactError",
    "LightGBMPredictionStore",
    "ModelVersionExistsError",
]
