"""Schema-safe prediction orchestration with explicit unavailable outcomes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from geotrade._json_storage import (
    ArtifactNotFoundError,
    CorruptedArtifactError,
    IncompatibleArtifactError,
)
from geotrade.domain import Bias, Prediction, RiskRegime
from geotrade.market.features import MarketFeatureRow
from geotrade.risk.models import PredictionModelMetadata
from geotrade.risk.registry import PredictionModelRegistry


class PredictionUnavailableReason(StrEnum):
    MISSING_MODEL = "MISSING_MODEL"
    INSUFFICIENT_OBSERVATIONS = "INSUFFICIENT_OBSERVATIONS"
    MISSING_FEATURES = "MISSING_FEATURES"
    INVALID_MODEL = "INVALID_MODEL"
    INVALID_SCHEMA = "INVALID_SCHEMA"
    FUTURE_INFORMATION = "FUTURE_INFORMATION"


@dataclass(frozen=True)
class PredictionUnavailable:
    """Typed absence of a prediction; never contains fabricated signal values."""

    instrument: str
    region: str
    timestamp: datetime
    horizon: str
    reason: PredictionUnavailableReason
    detail: str


@dataclass(frozen=True)
class RiskRegimeThresholds:
    """Configured probability boundaries for the LOW/MEDIUM/HIGH risk labels."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.low, bool)
            or isinstance(self.high, bool)
            or not isinstance(self.low, (int, float))
            or not isinstance(self.high, (int, float))
            or not math.isfinite(self.low)
            or not math.isfinite(self.high)
            or not 0.0 <= self.low < self.high <= 1.0
        ):
            raise ValueError("risk thresholds must satisfy 0 <= low < high <= 1")


class PredictionValidationError(ValueError):
    def __init__(self, reason: PredictionUnavailableReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class PredictionValidator:
    """Validate point-in-time features against immutable model metadata."""

    def validate(
        self,
        feature: MarketFeatureRow,
        metadata: PredictionModelMetadata,
        *,
        prediction_time: datetime,
        horizon: str,
    ) -> tuple[float, ...]:
        if prediction_time.tzinfo is None or prediction_time.utcoffset() is None:
            raise PredictionValidationError(
                PredictionUnavailableReason.FUTURE_INFORMATION,
                "prediction_time must be timezone-aware",
            )
        if horizon != metadata.horizon:
            raise PredictionValidationError(
                PredictionUnavailableReason.INVALID_SCHEMA,
                "requested prediction horizon does not match model metadata",
            )
        if feature.feature_version != metadata.feature_version:
            raise PredictionValidationError(
                PredictionUnavailableReason.INVALID_SCHEMA,
                "feature version does not match model metadata",
            )
        if feature.schema_version != metadata.feature_schema_version:
            raise PredictionValidationError(
                PredictionUnavailableReason.INVALID_SCHEMA,
                "feature schema version does not match model metadata",
            )
        if not feature.values:
            raise PredictionValidationError(
                PredictionUnavailableReason.MISSING_FEATURES,
                "feature row contains no values",
            )
        supplied_names = tuple(feature.values)
        if not set(metadata.feature_names).issubset(supplied_names):
            raise PredictionValidationError(
                PredictionUnavailableReason.MISSING_FEATURES,
                "one or more model features are missing",
            )
        if supplied_names != metadata.feature_names:
            raise PredictionValidationError(
                PredictionUnavailableReason.INVALID_SCHEMA,
                "feature names or ordering do not match model metadata",
            )
        if len(metadata.feature_types) != len(feature.values) or any(
            feature_type != "float64" for feature_type in metadata.feature_types
        ):
            raise PredictionValidationError(
                PredictionUnavailableReason.INVALID_SCHEMA,
                "feature types do not match model metadata",
            )
        vector: list[float] = []
        for name in metadata.feature_names:
            value = feature.values[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise PredictionValidationError(
                    PredictionUnavailableReason.INVALID_SCHEMA,
                    f"feature {name!r} is not a finite numeric value",
                )
            vector.append(float(value))

        timestamp = feature.timestamp.astimezone(UTC)
        prediction_timestamp = prediction_time.astimezone(UTC)
        if timestamp > prediction_timestamp:
            raise PredictionValidationError(
                PredictionUnavailableReason.FUTURE_INFORMATION,
                "feature observation is later than prediction_time",
            )
        if timestamp <= metadata.training_end.astimezone(UTC):
            raise PredictionValidationError(
                PredictionUnavailableReason.FUTURE_INFORMATION,
                "feature observation is inside the model training period",
            )
        if prediction_timestamp < metadata.trained_at.astimezone(UTC):
            raise PredictionValidationError(
                PredictionUnavailableReason.FUTURE_INFORMATION,
                "model was not available at prediction_time",
            )
        return tuple(vector)


class MarketRiskPredictor:
    """Inference facade that returns unavailable statuses instead of fake scores."""

    def __init__(
        self,
        registry: PredictionModelRegistry,
        *,
        regime_thresholds: RiskRegimeThresholds,
        validator: PredictionValidator | None = None,
    ) -> None:
        self.registry = registry
        self.validator = validator if validator is not None else PredictionValidator()
        self.regime_thresholds = regime_thresholds

    def predict(
        self,
        *,
        instrument: str,
        region: str,
        prediction_time: datetime,
        horizon: str,
        model_version: str,
        feature: MarketFeatureRow | None,
    ) -> Prediction | PredictionUnavailable:
        """Predict with the requested exact model, or report why it is unavailable."""
        unavailable_fields = (instrument, region, horizon, model_version)
        if any(not isinstance(value, str) or not value.strip() for value in unavailable_fields):
            raise ValueError("instrument, region, horizon, and model_version are required")
        if prediction_time.tzinfo is None or prediction_time.utcoffset() is None:
            raise ValueError("prediction_time must be timezone-aware")
        if feature is None:
            return self._unavailable(
                instrument,
                region,
                prediction_time,
                horizon,
                PredictionUnavailableReason.INSUFFICIENT_OBSERVATIONS,
                "no feature row is available",
            )
        if feature.instrument != instrument:
            return self._unavailable(
                instrument,
                region,
                prediction_time,
                horizon,
                PredictionUnavailableReason.INVALID_SCHEMA,
                "feature instrument does not match the requested instrument",
            )
        try:
            model = self.registry.get(
                model_version,
                expected_feature_version=feature.feature_version,
                expected_schema_version=feature.schema_version,
                expected_horizon=horizon,
            )
        except (ArtifactNotFoundError, KeyError) as error:
            return self._unavailable(
                instrument,
                region,
                prediction_time,
                horizon,
                PredictionUnavailableReason.MISSING_MODEL,
                str(error),
            )
        except IncompatibleArtifactError as error:
            return self._unavailable(
                instrument,
                region,
                prediction_time,
                horizon,
                PredictionUnavailableReason.INVALID_SCHEMA,
                str(error),
            )
        except (CorruptedArtifactError, ValueError, TypeError) as error:
            return self._unavailable(
                instrument,
                region,
                prediction_time,
                horizon,
                PredictionUnavailableReason.INVALID_MODEL,
                str(error),
            )
        try:
            vector = self.validator.validate(
                feature,
                model.metadata,
                prediction_time=prediction_time,
                horizon=horizon,
            )
        except PredictionValidationError as error:
            return self._unavailable(
                instrument,
                region,
                prediction_time,
                horizon,
                error.reason,
                str(error),
            )

        try:
            risk_probability = float(model.predict_risk_probability(vector))
            bias_probabilities = model.predict_bias_probabilities(vector)
            validated_bias = _validated_probabilities(bias_probabilities)
            if not math.isfinite(risk_probability) or not 0.0 <= risk_probability <= 1.0:
                raise ValueError("risk model returned probability outside [0, 1]")
            bias = max(validated_bias, key=validated_bias.__getitem__)
        except (ValueError, TypeError, ArithmeticError) as error:
            return self._unavailable(
                instrument,
                region,
                prediction_time,
                horizon,
                PredictionUnavailableReason.INVALID_MODEL,
                str(error),
            )

        if risk_probability < self.regime_thresholds.low:
            regime = RiskRegime.LOW
        elif risk_probability < self.regime_thresholds.high:
            regime = RiskRegime.MEDIUM
        else:
            regime = RiskRegime.HIGH
        confidence = validated_bias[bias] if model.metadata.probabilities_calibrated else 0.0
        return Prediction(
            instrument=instrument,
            region=region,
            timestamp=prediction_time.astimezone(UTC),
            horizon=horizon,
            volatility_risk=risk_probability,
            bias=bias,
            risk_regime=regime,
            confidence=confidence,
            model_version=model.metadata.model_version,
            feature_version=model.metadata.feature_version,
        )

    @staticmethod
    def _unavailable(
        instrument: str,
        region: str,
        timestamp: datetime,
        horizon: str,
        reason: PredictionUnavailableReason,
        detail: str,
    ) -> PredictionUnavailable:
        return PredictionUnavailable(
            instrument=instrument,
            region=region,
            timestamp=timestamp.astimezone(UTC),
            horizon=horizon,
            reason=reason,
            detail=detail,
        )


def _validated_probabilities(values: Mapping[Bias, float]) -> dict[Bias, float]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("bias model returned no classes")
    normalized: dict[Bias, float] = {}
    for label, probability in values.items():
        try:
            bias = Bias(label)
        except (TypeError, ValueError) as error:
            raise ValueError(f"bias model returned unknown class: {label}") from error
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0
        ):
            raise ValueError("bias model probabilities must be finite values in [0, 1]")
        normalized[bias] = float(probability)
    if not math.isclose(math.fsum(normalized.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("bias class probabilities must sum to 1")
    return normalized


__all__ = [
    "MarketRiskPredictor",
    "PredictionUnavailable",
    "PredictionUnavailableReason",
    "PredictionValidationError",
    "PredictionValidator",
]
