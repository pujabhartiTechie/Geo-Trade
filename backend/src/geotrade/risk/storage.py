"""Safe JSON persistence for the supported scikit-learn risk-model baseline."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from geotrade._json_storage import (
    ArtifactNotFoundError,
    CorruptedArtifactError,
    IncompatibleArtifactError,
    read_json_artifact,
    write_json_artifact,
)
from geotrade.domain import Bias
from geotrade.risk.predictor import TrainedRiskModel
from geotrade.risk.versioning import ModelMetadata

_ARTIFACT_TYPE = "geotrade.risk-model"
_FORMAT_VERSION = 1
_ALGORITHM = "standard-scaler-logistic-regression-v1"
_VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_LOGISTIC_PARAMETERS = (
    "C",
    "class_weight",
    "dual",
    "fit_intercept",
    "intercept_scaling",
    "l1_ratio",
    "max_iter",
    "n_jobs",
    "penalty",
    "random_state",
    "solver",
    "tol",
    "verbose",
    "warm_start",
)


@dataclass(frozen=True)
class LoadedRiskModel:
    model: TrainedRiskModel
    metadata: ModelMetadata


class RiskModelVersionExistsError(FileExistsError):
    """An immutable legacy baseline model version already has an artifact."""


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("model timestamps must be timezone-aware")
    return value.astimezone(UTC).isoformat()


def _read_timestamp(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO timestamp")
    result = datetime.fromisoformat(value)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return result.astimezone(UTC)


def _scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _array(value: Any, name: str, *, dimensions: int) -> np.ndarray:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    result = np.asarray(value, dtype=float)
    if result.ndim != dimensions or not np.isfinite(result).all():
        raise ValueError(f"{name} has invalid dimensions or values")
    return result


def _classifier_to_json(classifier: LogisticRegression) -> dict[str, Any]:
    parameters = classifier.get_params(deep=False)
    return {
        "parameters": {name: parameters[name] for name in _LOGISTIC_PARAMETERS},
        "classes": [value.item() if isinstance(value, np.generic) else value
                    for value in classifier.classes_],
        "coefficients": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
        "n_features_in": int(classifier.n_features_in_),
        "iterations": classifier.n_iter_.tolist(),
    }


def _pipeline_to_json(pipeline: Pipeline) -> dict[str, Any]:
    if tuple(name for name, _ in pipeline.steps) != ("scale", "classifier"):
        raise ValueError("only the supported scale/classifier pipeline can be persisted")
    scaler = pipeline.named_steps["scale"]
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(scaler, StandardScaler) or not isinstance(
        classifier, LogisticRegression
    ):
        raise ValueError("risk model contains unsupported estimator types")
    sample_count = np.asarray(scaler.n_samples_seen_)
    if sample_count.ndim != 0:
        raise ValueError("weighted scaler state is not supported")
    return {
        "scaler": {
            "with_mean": scaler.with_mean,
            "with_std": scaler.with_std,
            "mean": scaler.mean_.tolist(),
            "variance": scaler.var_.tolist(),
            "scale": scaler.scale_.tolist(),
            "n_features_in": int(scaler.n_features_in_),
            "n_samples_seen": float(sample_count),
        },
        "classifier": _classifier_to_json(classifier),
    }


def _pipeline_from_json(value: Any) -> Pipeline:
    if not isinstance(value, dict) or set(value) != {"scaler", "classifier"}:
        raise ValueError("pipeline state has invalid fields")
    scaler_data = value["scaler"]
    classifier_data = value["classifier"]
    if not isinstance(scaler_data, dict) or not isinstance(classifier_data, dict):
        raise ValueError("pipeline estimator state must be JSON objects")

    scaler = StandardScaler(
        with_mean=scaler_data.get("with_mean"),
        with_std=scaler_data.get("with_std"),
    )
    scaler.mean_ = _array(scaler_data.get("mean"), "scaler mean", dimensions=1)
    scaler.var_ = _array(scaler_data.get("variance"), "scaler variance", dimensions=1)
    scaler.scale_ = _array(scaler_data.get("scale"), "scaler scale", dimensions=1)
    scaler.n_features_in_ = int(scaler_data.get("n_features_in"))
    scaler.n_samples_seen_ = _scalar(
        scaler_data.get("n_samples_seen"), "scaler sample count"
    )
    if (
        scaler.n_features_in_ < 1
        or len(scaler.mean_) != scaler.n_features_in_
        or len(scaler.var_) != scaler.n_features_in_
        or len(scaler.scale_) != scaler.n_features_in_
        or scaler.n_samples_seen_ < 1
        or (scaler.with_std and (scaler.scale_ <= 0.0).any())
    ):
        raise ValueError("scaler state is internally inconsistent")

    expected_classifier_fields = {
        "parameters",
        "classes",
        "coefficients",
        "intercept",
        "n_features_in",
        "iterations",
    }
    if set(classifier_data) != expected_classifier_fields:
        raise ValueError("classifier state has invalid fields")
    parameters = classifier_data["parameters"]
    classes = classifier_data["classes"]
    if (
        not isinstance(parameters, dict)
        or set(parameters) != set(_LOGISTIC_PARAMETERS)
        or not isinstance(classes, list)
        or len(classes) < 2
        or any(not isinstance(item, (str, int, float, bool)) for item in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("classifier parameters or classes are invalid")
    classifier = LogisticRegression(**parameters)
    classifier.classes_ = np.asarray(classes)
    classifier.coef_ = _array(
        classifier_data["coefficients"], "classifier coefficients", dimensions=2
    )
    classifier.intercept_ = _array(
        classifier_data["intercept"], "classifier intercept", dimensions=1
    )
    classifier.n_features_in_ = int(classifier_data["n_features_in"])
    classifier.n_iter_ = _array(
        classifier_data["iterations"], "classifier iterations", dimensions=1
    ).astype(int)
    expected_rows = 1 if len(classifier.classes_) == 2 else len(classifier.classes_)
    if (
        classifier.n_features_in_ != scaler.n_features_in_
        or classifier.coef_.shape[1] != classifier.n_features_in_
        or classifier.coef_.shape[0] != expected_rows
        or len(classifier.intercept_) != expected_rows
        or len(classifier.n_iter_) != 1
    ):
        raise ValueError("classifier state is internally inconsistent")
    return Pipeline([("scale", scaler), ("classifier", classifier)])


def _metadata_to_json(metadata: ModelMetadata) -> dict[str, Any]:
    return {
        "model_version": metadata.model_version,
        "feature_version": metadata.feature_version,
        "algorithm": metadata.algorithm,
        "created_at": _timestamp(metadata.created_at),
        "training_end": _timestamp(metadata.training_end),
        "training_samples": metadata.training_samples,
        "evaluation_metrics": [list(item) for item in metadata.evaluation_metrics],
        "evaluated_folds": metadata.evaluated_folds,
        "training_configuration": [list(item) for item in metadata.training_configuration],
    }


def _metadata_from_json(value: Any) -> ModelMetadata:
    expected_fields = {
        "model_version",
        "feature_version",
        "algorithm",
        "created_at",
        "training_end",
        "training_samples",
        "evaluation_metrics",
        "evaluated_folds",
        "training_configuration",
    }
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise ValueError("model metadata has invalid fields")
    metric_values = value["evaluation_metrics"]
    configuration = value["training_configuration"]
    if (
        not isinstance(metric_values, list)
        or not isinstance(configuration, list)
        or any(not isinstance(item, list) or len(item) != 2 for item in metric_values)
        or any(not isinstance(item, list) or len(item) != 2 for item in configuration)
        or not isinstance(value["model_version"], str)
        or not isinstance(value["feature_version"], str)
        or not isinstance(value["algorithm"], str)
        or isinstance(value["training_samples"], bool)
        or not isinstance(value["training_samples"], int)
        or isinstance(value["evaluated_folds"], bool)
        or not isinstance(value["evaluated_folds"], int)
    ):
        raise ValueError("model metadata collections are malformed")
    return ModelMetadata(
        model_version=value["model_version"],
        feature_version=value["feature_version"],
        algorithm=value["algorithm"],
        created_at=_read_timestamp(value["created_at"], "created_at"),
        training_end=_read_timestamp(value["training_end"], "training_end"),
        training_samples=int(value["training_samples"]),
        evaluation_metrics=tuple((str(name), float(score)) for name, score in metric_values),
        evaluated_folds=int(value["evaluated_folds"]),
        training_configuration=tuple(
            (str(name), setting) for name, setting in configuration
        ),
    )


class RiskModelStore:
    """Persist exact model versions as checksummed, non-executable JSON artifacts.

    The store serializes the fitted scaler and logistic-regression coefficients,
    rather than using pickle/joblib. It intentionally supports the baseline
    estimator pipeline only.
    """

    def __init__(self, artifact_dir: str | Path) -> None:
        self.artifact_dir = Path(artifact_dir)

    def _path(self, model_version: str) -> Path:
        if not isinstance(model_version, str) or not _VERSION_PATTERN.fullmatch(
            model_version
        ):
            raise ValueError("model_version must be a safe filename component")
        return self.artifact_dir / f"{model_version}.json"

    def save(
        self,
        model: TrainedRiskModel,
        *,
        metadata: ModelMetadata | None = None,
    ) -> Path:
        """Persist a model; performance metrics are included only if evaluated."""
        path = self._path(model.model_version)
        if (
            not model.feature_version.strip()
            or not model.feature_names
            or any(not name for name in model.feature_names)
            or len(set(model.feature_names)) != len(model.feature_names)
            or model.training_samples < 2
            or model.volatility_classifier.named_steps["scale"].n_features_in_
            != len(model.feature_names)
            or model.bias_classifier.named_steps["scale"].n_features_in_
            != len(model.feature_names)
            or list(model.volatility_classifier.classes_) != [0, 1]
            or any(
                label not in {bias.value for bias in Bias}
                for label in model.bias_classifier.classes_
            )
        ):
            raise ValueError("trained model state is not compatible with this store")
        if metadata is None:
            metadata = ModelMetadata(
                model_version=model.model_version,
                feature_version=model.feature_version,
                algorithm=_ALGORITHM,
                created_at=model.trained_at,
                training_end=model.training_end,
                training_samples=model.training_samples,
                training_configuration=model.training_configuration,
            )
        if (
            metadata.model_version != model.model_version
            or metadata.feature_version != model.feature_version
            or metadata.training_samples != model.training_samples
            or metadata.training_end.astimezone(UTC)
            != model.training_end.astimezone(UTC)
            or metadata.created_at.astimezone(UTC) < model.trained_at.astimezone(UTC)
        ):
            raise ValueError("metadata does not describe the supplied trained model")
        if metadata.algorithm != _ALGORITHM:
            raise ValueError(f"unsupported persisted model algorithm: {metadata.algorithm}")
        if metadata.training_configuration and (
            metadata.training_configuration != model.training_configuration
        ):
            raise ValueError("metadata training configuration does not match the model")

        payload = {
            "model_version": model.model_version,
            "feature_version": model.feature_version,
            "feature_names": list(model.feature_names),
            "training_samples": model.training_samples,
            "training_end": _timestamp(model.training_end),
            "trained_at": _timestamp(model.trained_at),
            "training_configuration": [list(item) for item in model.training_configuration],
            "scikit_learn_version": sklearn.__version__,
            "algorithm": _ALGORITHM,
            "volatility_classifier": _pipeline_to_json(model.volatility_classifier),
            "bias_classifier": _pipeline_to_json(model.bias_classifier),
            "metadata": _metadata_to_json(metadata),
        }
        try:
            write_json_artifact(
                path,
                artifact_type=_ARTIFACT_TYPE,
                format_version=_FORMAT_VERSION,
                payload=payload,
                overwrite=False,
            )
        except FileExistsError as error:
            raise RiskModelVersionExistsError(
                f"model version already exists: {model.model_version}"
            ) from error
        return path

    def load_artifact(
        self,
        model_version: str,
        *,
        expected_feature_version: str | None = None,
    ) -> LoadedRiskModel:
        """Load only the exact requested version, rejecting incompatible state."""
        payload = read_json_artifact(
            self._path(model_version),
            artifact_type=_ARTIFACT_TYPE,
            format_version=_FORMAT_VERSION,
        )
        try:
            expected_fields = {
                "model_version",
                "feature_version",
                "feature_names",
                "training_samples",
                "training_end",
                "trained_at",
                "training_configuration",
                "scikit_learn_version",
                "algorithm",
                "volatility_classifier",
                "bias_classifier",
                "metadata",
            }
            if set(payload) != expected_fields:
                raise ValueError("risk model artifact has invalid fields")
            if payload["model_version"] != model_version:
                raise ValueError("artifact version does not match its requested filename")
            if payload["algorithm"] != _ALGORITHM:
                raise IncompatibleArtifactError("risk model algorithm is not supported")
            if payload["scikit_learn_version"] != sklearn.__version__:
                raise IncompatibleArtifactError(
                    "artifact scikit-learn version differs from the installed version"
                )
            feature_version = payload["feature_version"]
            if not isinstance(feature_version, str) or not feature_version.strip():
                raise ValueError("artifact feature version is invalid")
            if (
                expected_feature_version is not None
                and feature_version != expected_feature_version
            ):
                raise IncompatibleArtifactError(
                    "artifact feature version does not match the requested version"
                )
            names = payload["feature_names"]
            if (
                not isinstance(names, list)
                or not names
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError("artifact feature names are invalid")
            configuration_data = payload["training_configuration"]
            if (
                not isinstance(configuration_data, list)
                or any(
                    not isinstance(item, list)
                    or len(item) != 2
                    or not isinstance(item[0], str)
                    or not isinstance(item[1], (str, int, float, bool, type(None)))
                    for item in configuration_data
                )
            ):
                raise ValueError("artifact training configuration is malformed")
            configuration = tuple(
                (name, setting) for name, setting in configuration_data
            )
            if len({name for name, _ in configuration}) != len(configuration):
                raise ValueError("artifact training configuration has duplicate names")
            if (
                isinstance(payload["training_samples"], bool)
                or not isinstance(payload["training_samples"], int)
            ):
                raise ValueError("artifact training sample count is invalid")
            sample_count = payload["training_samples"]
            if sample_count < 2:
                raise ValueError("artifact training sample count is invalid")
            model = TrainedRiskModel(
                volatility_classifier=_pipeline_from_json(
                    payload["volatility_classifier"]
                ),
                bias_classifier=_pipeline_from_json(payload["bias_classifier"]),
                feature_names=tuple(names),
                model_version=model_version,
                feature_version=feature_version,
                training_samples=sample_count,
                training_end=_read_timestamp(payload["training_end"], "training_end"),
                trained_at=_read_timestamp(payload["trained_at"], "trained_at"),
                training_configuration=configuration,
            )
            if (
                list(model.volatility_classifier.classes_) != [0, 1]
                or any(
                    label not in {bias.value for bias in Bias}
                    for label in model.bias_classifier.classes_
                )
            ):
                raise ValueError("artifact classifier classes do not match risk targets")
            if (
                model.volatility_classifier.named_steps["scale"].n_features_in_
                != len(names)
                or model.bias_classifier.named_steps["scale"].n_features_in_
                != len(names)
                or model.trained_at.astimezone(UTC)
                < model.training_end.astimezone(UTC)
            ):
                raise ValueError("artifact training state is inconsistent")
            metadata = _metadata_from_json(payload["metadata"])
            if (
                metadata.model_version != model.model_version
                or metadata.feature_version != model.feature_version
                or metadata.training_samples != model.training_samples
                or metadata.training_end.astimezone(UTC)
                != model.training_end.astimezone(UTC)
                or metadata.created_at.astimezone(UTC)
                < model.trained_at.astimezone(UTC)
                or (
                    metadata.training_configuration
                    and metadata.training_configuration != model.training_configuration
                )
                or metadata.algorithm != _ALGORITHM
            ):
                raise ValueError("artifact metadata does not match its model")
            return LoadedRiskModel(model=model, metadata=metadata)
        except IncompatibleArtifactError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise CorruptedArtifactError("risk model artifact state is invalid") from error

    def load(
        self,
        model_version: str,
        *,
        expected_feature_version: str | None = None,
    ) -> TrainedRiskModel:
        """Load the model only, while preserving the explicit version requirement."""
        return self.load_artifact(
            model_version,
            expected_feature_version=expected_feature_version,
        ).model


__all__ = [
    "ArtifactNotFoundError",
    "CorruptedArtifactError",
    "IncompatibleArtifactError",
    "LoadedRiskModel",
    "RiskModelStore",
]
