"""Leakage-aware evaluation of supplied historical market observations."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sklearn.base import BaseEstimator  # type: ignore[import-untyped]

from geotrade.domain import MarketObservation
from geotrade.market.features import build_market_features
from geotrade.risk.predictor import make_volatility_spike_labels
from geotrade.risk.validation import (
    ClassificationMetrics,
    ValidationReport,
    walk_forward_validate,
)


@dataclass(frozen=True)
class HistoricalEvaluationFold:
    sample_count: int
    positive_samples: int
    negative_samples: int
    start: datetime
    end: datetime
    model_metrics: ClassificationMetrics | None
    baseline_metrics: ClassificationMetrics | None
    skipped_reason: str | None


@dataclass(frozen=True)
class HistoricalEvaluationReport:
    instrument: str
    horizon: int
    observation_count: int
    feature_sample_count: int
    label_sample_count: int
    matched_sample_count: int
    positive_samples: int
    negative_samples: int
    positive_rate: float | None
    sample_start: datetime | None
    sample_end: datetime | None
    evaluation_sample_count: int
    evaluation_start: datetime | None
    evaluation_end: datetime | None
    folds: tuple[HistoricalEvaluationFold, ...]
    validation: ValidationReport


def evaluate_historical_market_data(
    observations: Sequence[MarketObservation],
    *,
    horizon: int,
    gap: int,
    classification_threshold: float,
    n_splits: int = 5,
    minimum_train_size: int | None = None,
    threshold_lookback: int,
    quantile: float,
    minimum_history: int,
    feature_version: str = "market-features-v1",
    instrument: str | None = None,
    estimator: BaseEstimator | None = None,
) -> HistoricalEvaluationReport:
    """Compare LightGBM (by default) with a historical-rate baseline.

    The target is a volatility spike in the next ``horizon`` observations,
    defined by ``make_volatility_spike_labels``. Because each label looks
    forward by that horizon, evaluation requires a purge ``gap >= horizon``.
    Supply one instrument at a time so folds cannot mix separate time series.
    A different sklearn-compatible estimator, such as logistic regression,
    must be passed explicitly. No metrics are fabricated when history is
    insufficient.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if gap < horizon:
        raise ValueError("gap must be at least the forward-label horizon")
    if not observations:
        raise ValueError("at least one historical observation is required")
    available_instruments = {item.instrument for item in observations}
    if instrument is None:
        if len(available_instruments) != 1:
            raise ValueError("select exactly one instrument for historical evaluation")
        instrument = next(iter(available_instruments))
    if instrument not in available_instruments:
        raise ValueError(f"no observations found for instrument: {instrument}")
    selected = [item for item in observations if item.instrument == instrument]
    features = build_market_features(
        selected,
        feature_version=feature_version,
    )
    labels = make_volatility_spike_labels(
        selected,
        horizon=horizon,
        threshold_lookback=threshold_lookback,
        quantile=quantile,
        minimum_history=minimum_history,
    )
    matched = [
        (feature, labels[(feature.instrument, feature.timestamp)])
        for feature in features
        if (feature.instrument, feature.timestamp) in labels
    ]
    matched_features = [item[0] for item in matched]
    matched_labels = [item[1] for item in matched]
    validation = walk_forward_validate(
        matched_features,
        matched_labels,
        n_splits=n_splits,
        gap=gap,
        classification_threshold=classification_threshold,
        minimum_train_size=minimum_train_size,
        estimator=estimator,
    )
    class_counts = Counter(matched_labels)
    evaluated_folds: list[HistoricalEvaluationFold] = []
    for fold in validation.folds:
        indices = fold.split.test_indices
        test_labels = [matched_labels[index] for index in indices]
        times = [matched_features[index].timestamp for index in indices]
        evaluated_folds.append(
            HistoricalEvaluationFold(
                sample_count=len(indices),
                positive_samples=sum(test_labels),
                negative_samples=len(test_labels) - sum(test_labels),
                start=min(times),
                end=max(times),
                model_metrics=fold.metrics,
                baseline_metrics=fold.baseline_metrics,
                skipped_reason=fold.skipped_reason,
            )
        )
    scoreable = [fold for fold in evaluated_folds if fold.model_metrics is not None]
    evaluation_times = [
        matched_features[index].timestamp
        for fold in validation.folds
        if fold.metrics is not None
        for index in fold.split.test_indices
    ]
    return HistoricalEvaluationReport(
        instrument=instrument,
        horizon=horizon,
        observation_count=len(selected),
        feature_sample_count=len(features),
        label_sample_count=len(labels),
        matched_sample_count=len(matched),
        positive_samples=class_counts[1],
        negative_samples=class_counts[0],
        positive_rate=(class_counts[1] / len(matched)) if matched else None,
        sample_start=matched_features[0].timestamp if matched_features else None,
        sample_end=matched_features[-1].timestamp if matched_features else None,
        evaluation_sample_count=sum(fold.sample_count for fold in scoreable),
        evaluation_start=min(evaluation_times) if evaluation_times else None,
        evaluation_end=max(evaluation_times) if evaluation_times else None,
        folds=tuple(evaluated_folds),
        validation=validation,
    )


__all__ = [
    "HistoricalEvaluationFold",
    "HistoricalEvaluationReport",
    "evaluate_historical_market_data",
]
