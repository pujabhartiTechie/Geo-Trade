"""Injectable prediction-model contracts and explicit LightGBM training."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

import lightgbm as lgb
import numpy as np

from geotrade.domain import Bias
from geotrade.market.features import FeatureBuilder, MarketFeatureRow


class Booster(Protocol):
    def predict(self, data: Sequence[Sequence[float]]) -> object: ...

    def model_to_string(self) -> str: ...


@dataclass(frozen=True)
class PredictionModelMetadata:
    """Immutable model identity and deployment compatibility metadata."""

    model_version: str
    feature_version: str
    feature_schema_version: str
    feature_names: tuple[str, ...]
    feature_types: tuple[str, ...]
    horizon: str
    training_samples: int
    training_end: datetime
    trained_at: datetime
    algorithm: str = "lightgbm"
    probabilities_calibrated: bool = False
    calibration_method: str | None = None
    training_configuration: tuple[
        tuple[str, str | int | float | bool | None], ...
    ] = ()

    def __post_init__(self) -> None:
        for name in (
            "model_version",
            "feature_version",
            "feature_schema_version",
            "horizon",
            "algorithm",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")
        if (
            not isinstance(self.feature_names, tuple)
            or not self.feature_names
            or any(not isinstance(name, str) for name in self.feature_names)
            or len(set(self.feature_names)) != len(self.feature_names)
        ):
            raise ValueError("feature_names must be nonempty and unique")
        if not isinstance(self.feature_types, tuple) or any(
            not isinstance(value, str) for value in self.feature_types
        ):
            raise ValueError("feature_types must be a tuple of strings")
        if len(self.feature_names) != len(self.feature_types):
            raise ValueError("feature_types must align with feature_names")
        if any(not name.strip() for name in self.feature_names):
            raise ValueError("feature_names must not be blank")
        if any(value != "float64" for value in self.feature_types):
            raise ValueError("only float64 model features are supported")
        if type(self.training_samples) is not int or self.training_samples < 2:
            raise ValueError("training_samples must be an integer of at least 2")
        for name, value in (
            ("training_end", self.training_end),
            ("trained_at", self.trained_at),
        ):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")
        if self.trained_at.astimezone(UTC) < self.training_end.astimezone(UTC):
            raise ValueError("trained_at cannot precede training_end")
        if not isinstance(self.probabilities_calibrated, bool):
            raise ValueError("probabilities_calibrated must be boolean")
        if self.probabilities_calibrated and (
            not isinstance(self.calibration_method, str)
            or not self.calibration_method.strip()
        ):
            raise ValueError("calibrated probabilities require a calibration_method")
        if not self.probabilities_calibrated and self.calibration_method is not None:
            raise ValueError("uncalibrated probabilities cannot specify a calibration_method")
        for name, value in self.training_configuration:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("training configuration names must not be blank")
            if not isinstance(value, (str, int, float, bool, type(None))):
                raise ValueError("training configuration values must be scalar")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("training configuration values must be finite")


class PredictionModel(Protocol):
    """Inference-only interface; no training or persistence is implied."""

    @property
    def metadata(self) -> PredictionModelMetadata: ...

    def predict_risk_probability(self, features: Sequence[float]) -> float: ...

    def predict_bias_probabilities(
        self, features: Sequence[float]
    ) -> Mapping[Bias, float]: ...


@dataclass(frozen=True)
class LightGBMPredictionModel:
    """Two fitted LightGBM boosters bound to one feature schema and horizon."""

    metadata: PredictionModelMetadata
    risk_booster: Booster
    bias_booster: Booster
    bias_classes: tuple[Bias, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.bias_classes, tuple)
            or len(self.bias_classes) < 2
            or any(not isinstance(item, Bias) for item in self.bias_classes)
            or len(set(self.bias_classes)) != len(self.bias_classes)
        ):
            raise ValueError("bias_classes must contain at least two unique classes")

    def predict_risk_probability(self, features: Sequence[float]) -> float:
        try:
            result = self.risk_booster.predict([list(features)])
        except lgb.basic.LightGBMError as error:
            raise ValueError("risk booster inference failed") from error
        probability = _single_probability(result, "risk booster")
        return probability

    def predict_bias_probabilities(
        self, features: Sequence[float]
    ) -> Mapping[Bias, float]:
        try:
            result = self.bias_booster.predict([list(features)])
        except lgb.basic.LightGBMError as error:
            raise ValueError("bias booster inference failed") from error
        probabilities = _probability_vector(result, "bias booster")
        if len(probabilities) != len(self.bias_classes):
            raise ValueError("bias booster output does not match its declared classes")
        return dict(zip(self.bias_classes, probabilities, strict=True))


def _as_floats(value: object, name: str) -> list[float]:
    try:
        values = np.asarray(value, dtype=float).reshape(-1).tolist()
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} returned invalid probabilities") from error
    if not values or any(not math.isfinite(item) or not 0.0 <= item <= 1.0 for item in values):
        raise ValueError(f"{name} returned probabilities outside [0, 1]")
    return values


def _single_probability(value: object, name: str) -> float:
    values = _as_floats(value, name)
    if len(values) != 1:
        raise ValueError(f"{name} must return one probability for one row")
    return values[0]


def _probability_vector(value: object, name: str) -> list[float]:
    values = _as_floats(value, name)
    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"{name} class probabilities must sum to 1")
    return values


def fit_lightgbm_model(
    features: Sequence[MarketFeatureRow],
    volatility_labels: Sequence[int],
    bias_labels: Sequence[Bias | str],
    *,
    model_version: str,
    horizon: str,
    trained_at: datetime,
    feature_schema_version: str | None = None,
    num_boost_round: int = 100,
    num_threads: int = 2,
    training_configuration: Mapping[
        str, str | int | float | bool | None
    ] | None = None,
) -> LightGBMPredictionModel:
    """Train explicitly on supplied labels; no model is downloaded or auto-trained."""
    if len(features) != len(volatility_labels) or len(features) != len(bias_labels):
        raise ValueError("features and label sequences must have equal lengths")
    if len(features) < 2:
        raise ValueError("at least two training samples are required")
    if type(num_boost_round) is not int or num_boost_round < 1:
        raise ValueError("num_boost_round must be a positive integer")
    if type(num_threads) is not int or num_threads < 1:
        raise ValueError("num_threads must be a positive integer")
    if trained_at.tzinfo is None or trained_at.utcoffset() is None:
        raise ValueError("trained_at must be timezone-aware")
    if any(label not in (0, 1) or isinstance(label, bool) for label in volatility_labels):
        raise ValueError("volatility labels must be integer 0 or 1")
    if len(set(volatility_labels)) != 2:
        raise ValueError("volatility labels must contain both classes")

    schema = FeatureBuilder.schema_for(features)
    if feature_schema_version is not None and (
        schema.schema_version != feature_schema_version
    ):
        raise ValueError("feature schema version does not match requested version")
    timestamps = [row.timestamp.astimezone(UTC) for row in features]
    if any(
        later < earlier
        for earlier, later in zip(timestamps, timestamps[1:], strict=False)
    ):
        raise ValueError("training feature rows must be chronological")
    trained_at_utc = trained_at.astimezone(UTC)
    if timestamps[-1] > trained_at_utc:
        raise ValueError("training features cannot be later than trained_at")
    classes = tuple(sorted({Bias(label) for label in bias_labels}, key=lambda item: item.value))
    if len(classes) < 2:
        raise ValueError("bias labels must contain at least two classes")
    class_to_int = {label: index for index, label in enumerate(classes)}
    normalized_bias = [class_to_int[Bias(label)] for label in bias_labels]
    matrix = [
        [float(row.values[name]) for name in schema.feature_names] for row in features
    ]
    params: dict[str, str | int | float | bool] = {
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": num_threads,
        "seed": 0,
        "feature_fraction_seed": 0,
        "bagging_seed": 0,
    }
    if training_configuration:
        for name, value in training_configuration.items():
            if not name.strip() or value is None or isinstance(value, (list, dict)):
                raise ValueError("LightGBM training configuration must contain named scalar values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("training configuration values must be finite")
            params[name] = value
    risk_params = {**params, "objective": "binary", "metric": "binary_logloss"}
    bias_params = {
        **params,
        "objective": "multiclass",
        "metric": "multi_logloss",
        "num_class": len(classes),
    }
    risk_dataset = lgb.Dataset(
        np.asarray(matrix, dtype=np.float64),
        label=list(volatility_labels),
        feature_name=list(schema.feature_names),
        free_raw_data=False,
    )
    bias_dataset = lgb.Dataset(
        np.asarray(matrix, dtype=np.float64),
        label=normalized_bias,
        feature_name=list(schema.feature_names),
        free_raw_data=False,
    )
    risk_booster = lgb.train(risk_params, risk_dataset, num_boost_round=num_boost_round)
    bias_booster = lgb.train(bias_params, bias_dataset, num_boost_round=num_boost_round)
    configuration = tuple(
        sorted(
            {
                "num_boost_round": num_boost_round,
                "num_threads": num_threads,
                **(training_configuration or {}),
            }.items()
        )
    )
    metadata = PredictionModelMetadata(
        model_version=model_version,
        feature_version=schema.feature_version,
        feature_schema_version=schema.schema_version,
        feature_names=schema.feature_names,
        feature_types=schema.feature_types,
        horizon=horizon,
        training_samples=len(features),
        training_end=features[-1].timestamp,
        trained_at=trained_at_utc,
        algorithm="lightgbm-booster",
        training_configuration=configuration,
    )
    return LightGBMPredictionModel(
        metadata=metadata,
        risk_booster=risk_booster,
        bias_booster=bias_booster,
        bias_classes=classes,
    )
