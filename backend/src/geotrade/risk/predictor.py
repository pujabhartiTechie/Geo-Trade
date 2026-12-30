"""Legacy scikit-learn logistic baseline, separate from primary LightGBM inference."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import stdev

from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from geotrade.domain import Bias, MarketObservation, Prediction, RiskRegime
from geotrade.market.features import MarketFeatureRow


@dataclass(frozen=True)
class TrainedRiskModel:
    """Fitted estimators and their immutable feature/model identity."""

    volatility_classifier: Pipeline
    bias_classifier: Pipeline
    feature_names: tuple[str, ...]
    model_version: str
    feature_version: str
    training_samples: int
    training_end: datetime
    trained_at: datetime
    training_configuration: tuple[tuple[str, str | int | float | bool | None], ...] = ()


def _feature_matrix(
    rows: Sequence[MarketFeatureRow],
    feature_names: tuple[str, ...] | None = None,
) -> tuple[list[list[float]], tuple[str, ...]]:
    if not rows:
        raise ValueError("at least one feature row is required")
    names = feature_names or tuple(sorted(rows[0].values))
    if not names:
        raise ValueError("feature rows must contain at least one feature")
    matrix: list[list[float]] = []
    for row in rows:
        if tuple(sorted(row.values)) != names:
            raise ValueError("all feature rows must have the same feature names")
        values = [float(row.values[name]) for name in names]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("feature values must be finite")
        matrix.append(values)
    return matrix, names


def _new_classifier() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )


def fit_risk_model(
    features: Sequence[MarketFeatureRow],
    volatility_labels: Sequence[int],
    bias_labels: Sequence[Bias | str],
    *,
    model_version: str,
    feature_version: str,
    trained_at: datetime,
    minimum_samples: int = 20,
    training_configuration: Mapping[str, str | int | float | bool | None] | None = None,
) -> TrainedRiskModel:
    """Fit the explicitly named legacy logistic volatility and direction baseline.

    The model's logistic probabilities are not calibrated automatically. A
    temporal validation/calibration workflow must be run before treating them
    as calibrated probabilities. ``MarketRiskPredictor`` does not select this
    model type as a fallback.
    """
    if len(features) != len(volatility_labels) or len(features) != len(bias_labels):
        raise ValueError("features and both label sequences must have equal lengths")
    if len(features) < minimum_samples:
        raise ValueError(f"at least {minimum_samples} training samples are required")
    if minimum_samples < 2:
        raise ValueError("minimum_samples must be at least 2")
    if not model_version.strip() or not feature_version.strip():
        raise ValueError("model_version and feature_version must not be blank")
    if trained_at.tzinfo is None or trained_at.utcoffset() is None:
        raise ValueError("trained_at must be timezone-aware")
    if any(row.feature_version != feature_version for row in features):
        raise ValueError("feature row version does not match feature_version")
    timestamps = [row.timestamp for row in features]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:], strict=False)):
        raise ValueError("training feature rows must be chronological")
    trained_at_utc = trained_at.astimezone(UTC)
    if timestamps[-1].astimezone(UTC) > trained_at_utc:
        raise ValueError("training features cannot be later than trained_at")
    if any(label not in (0, 1) for label in volatility_labels):
        raise ValueError("volatility labels must be binary values 0 or 1")
    configuration: dict[str, str | int | float | bool | None] = {
        "minimum_samples": minimum_samples,
        "classifier": "sklearn.linear_model.LogisticRegression",
        "classifier_max_iter": 1000,
        "classifier_random_state": 0,
        "scaler": "sklearn.preprocessing.StandardScaler",
    }
    if training_configuration:
        for name, value in training_configuration.items():
            if not name.strip() or not isinstance(value, (str, int, float, bool, type(None))):
                raise ValueError("training configuration must contain named scalar values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("training configuration values must be finite")
            configuration[name] = value
    normalized_bias = [Bias(label).value for label in bias_labels]
    if len(set(volatility_labels)) != 2:
        raise ValueError("volatility training labels must contain both classes")
    if len(set(normalized_bias)) < 2:
        raise ValueError("bias training labels must contain at least two classes")

    matrix, names = _feature_matrix(features)
    volatility_classifier = _new_classifier().fit(matrix, list(volatility_labels))
    bias_classifier = _new_classifier().fit(matrix, normalized_bias)
    return TrainedRiskModel(
        volatility_classifier=volatility_classifier,
        bias_classifier=bias_classifier,
        feature_names=names,
        model_version=model_version,
        feature_version=feature_version,
        training_samples=len(features),
        training_end=features[-1].timestamp,
        trained_at=trained_at.astimezone(UTC),
        training_configuration=tuple(sorted(configuration.items())),
    )


def predict_risk(
    model: TrainedRiskModel,
    feature: MarketFeatureRow,
    *,
    region: str,
    horizon: str,
    low_threshold: float = 0.33,
    high_threshold: float = 0.66,
) -> Prediction:
    """Generate a legacy baseline Prediction with uncalibrated bias confidence."""
    if feature.feature_version != model.feature_version:
        raise ValueError("feature version does not match trained model")
    inference_time = feature.timestamp.astimezone(UTC)
    if inference_time <= model.training_end.astimezone(UTC):
        raise ValueError("inference feature timestamp must be after the training period")
    if inference_time <= model.trained_at.astimezone(UTC):
        raise ValueError("inference feature timestamp must be after the model was trained")
    if not 0.0 <= low_threshold < high_threshold <= 1.0:
        raise ValueError("regime thresholds must satisfy 0 <= low < high <= 1")
    matrix, _ = _feature_matrix([feature], model.feature_names)
    volatility_classes = list(model.volatility_classifier.classes_)
    if 1 not in volatility_classes:
        raise ValueError("trained volatility model has no positive class")
    volatility_probabilities = model.volatility_classifier.predict_proba(matrix)[0]
    risk_probability = float(volatility_probabilities[volatility_classes.index(1)])
    if risk_probability < low_threshold:
        regime = RiskRegime.LOW
    elif risk_probability < high_threshold:
        regime = RiskRegime.MEDIUM
    else:
        regime = RiskRegime.HIGH

    bias_probabilities = model.bias_classifier.predict_proba(matrix)[0]
    bias_classes = list(model.bias_classifier.classes_)
    best_index = max(range(len(bias_probabilities)), key=lambda index: bias_probabilities[index])
    bias = Bias(bias_classes[best_index])
    return Prediction(
        instrument=feature.instrument,
        region=region,
        timestamp=feature.timestamp,
        horizon=horizon,
        volatility_risk=risk_probability,
        bias=bias,
        risk_regime=regime,
        confidence=float(bias_probabilities[best_index]),
        model_version=model.model_version,
        feature_version=model.feature_version,
    )


def historical_baseline_probability(labels: Sequence[int], *, smoothing: float = 1.0) -> float:
    """Return a Beta-smoothed historical spike frequency for baseline comparison."""
    if not labels:
        raise ValueError("at least one historical label is required")
    if not math.isfinite(smoothing) or smoothing < 0.0:
        raise ValueError("smoothing must be finite and nonnegative")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("historical labels must be binary values 0 or 1")
    return (sum(labels) + smoothing) / (len(labels) + 2.0 * smoothing)


def _returns(observations: Sequence[MarketObservation]) -> list[float | None]:
    ordered = sorted(observations, key=lambda observation: observation.timestamp)
    if len({observation.timestamp for observation in ordered}) != len(ordered):
        raise ValueError("duplicate observation timestamps are not allowed")
    output: list[float | None] = []
    for index, observation in enumerate(ordered):
        if observation.period_return is not None:
            value = observation.period_return
        elif index == 0:
            value = None
        else:
            previous = ordered[index - 1]
            if previous.close <= 0.0 or observation.close <= 0.0:
                value = None
            else:
                value = observation.close / previous.close - 1.0
        if value is not None and not math.isfinite(value):
            raise ValueError("period returns must be finite")
        output.append(value)
    return output


def _realized_volatility(values: Sequence[float]) -> float:
    return abs(values[0]) if len(values) == 1 else stdev(values)


def _quantile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _instrument_groups(
    observations: Sequence[MarketObservation],
) -> dict[str, list[MarketObservation]]:
    grouped: dict[str, list[MarketObservation]] = {}
    for observation in observations:
        grouped.setdefault(observation.instrument, []).append(observation)
    return {
        instrument: sorted(items, key=lambda item: item.timestamp)
        for instrument, items in grouped.items()
    }


def make_volatility_spike_labels(
    observations: Sequence[MarketObservation],
    *,
    horizon: int,
    threshold_lookback: int = 252,
    quantile: float = 0.9,
    minimum_history: int = 60,
) -> dict[tuple[str, datetime], int]:
    """Label future horizon volatility above a trailing past-only quantile.

    For a one-period horizon, volatility is absolute return; for longer horizons
    it is sample standard deviation. Incomplete horizons or history are omitted.
    """
    if horizon < 1 or threshold_lookback < 1 or minimum_history < 1:
        raise ValueError("horizon and history lengths must be positive")
    if minimum_history > threshold_lookback:
        raise ValueError("minimum_history cannot exceed threshold_lookback")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be strictly between 0 and 1")

    labels: dict[tuple[str, datetime], int] = {}
    for instrument, rows in _instrument_groups(observations).items():
        returns = _returns(rows)
        historical_volatility: list[float | None] = [None] * len(rows)
        for end in range(horizon - 1, len(rows)):
            window = returns[end - horizon + 1 : end + 1]
            valid_window = [value for value in window if value is not None]
            if len(valid_window) == horizon:
                historical_volatility[end] = _realized_volatility(valid_window)

        for index in range(len(rows) - horizon):
            past_start = max(horizon - 1, index - threshold_lookback + 1)
            past = [
                value
                for value in historical_volatility[past_start : index + 1]
                if value is not None
            ]
            future = returns[index + 1 : index + horizon + 1]
            valid_future = [value for value in future if value is not None]
            if len(past) < minimum_history or len(valid_future) != horizon:
                continue
            threshold = _quantile(past, quantile)
            future_volatility = _realized_volatility(valid_future)
            labels[(instrument, rows[index].timestamp)] = int(future_volatility > threshold)
    return labels


def make_bias_labels(
    observations: Sequence[MarketObservation],
    *,
    horizon: int,
    neutral_band: float = 0.0,
) -> dict[tuple[str, datetime], Bias]:
    """Label future compounded return as bearish, neutral, or bullish."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not math.isfinite(neutral_band) or neutral_band < 0.0:
        raise ValueError("neutral_band must be finite and nonnegative")
    labels: dict[tuple[str, datetime], Bias] = {}
    for instrument, rows in _instrument_groups(observations).items():
        returns = _returns(rows)
        for index in range(len(rows) - horizon):
            future = returns[index + 1 : index + horizon + 1]
            valid_future = [value for value in future if value is not None]
            if len(valid_future) != horizon:
                continue
            compounded = math.prod(1.0 + value for value in valid_future) - 1.0
            if compounded > neutral_band:
                label = Bias.BULLISH
            elif compounded < -neutral_band:
                label = Bias.BEARISH
            else:
                label = Bias.NEUTRAL
            labels[(instrument, rows[index].timestamp)] = label
    return labels
