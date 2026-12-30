"""Chronological walk-forward validation and classification metrics."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss  # type: ignore[import-untyped]

from geotrade.market.features import MarketFeatureRow
from geotrade.risk.predictor import historical_baseline_probability


@dataclass(frozen=True)
class WalkForwardSplit:
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


@dataclass(frozen=True)
class ClassificationMetrics:
    sample_count: int
    positive_rate: float
    brier_score: float
    log_loss: float
    pr_auc: float | None
    accuracy: float
    precision: float
    recall: float
    f1_score: float


@dataclass(frozen=True)
class FoldEvaluation:
    split: WalkForwardSplit
    metrics: ClassificationMetrics | None
    baseline_metrics: ClassificationMetrics | None = None
    skipped_reason: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    folds: tuple[FoldEvaluation, ...]
    evaluated_folds: int
    skipped_folds: int
    mean_brier_score: float | None
    mean_log_loss: float | None
    mean_pr_auc: float | None
    mean_baseline_brier_score: float | None
    mean_baseline_log_loss: float | None
    mean_baseline_pr_auc: float | None
    message: str | None = None
    estimator_name: str | None = None


def walk_forward_splits(
    sample_count: int,
    *,
    n_splits: int = 5,
    gap: int = 0,
    minimum_train_size: int | None = None,
) -> tuple[WalkForwardSplit, ...]:
    """Create expanding training windows with a purged gap before each test fold."""
    if sample_count < 0:
        raise ValueError("sample_count cannot be negative")
    if n_splits < 1:
        raise ValueError("n_splits must be positive")
    if gap < 0:
        raise ValueError("gap cannot be negative")
    if minimum_train_size is not None and minimum_train_size < 1:
        raise ValueError("minimum_train_size must be positive")

    if minimum_train_size is None:
        usable = sample_count - gap * n_splits
        test_size = usable // (n_splits + 1)
        initial_train_size = test_size
    else:
        initial_train_size = minimum_train_size
        test_size = (sample_count - initial_train_size - gap * n_splits) // n_splits
    if test_size < 1 or initial_train_size < 1:
        return ()

    splits: list[WalkForwardSplit] = []
    for fold_index in range(n_splits):
        train_end = initial_train_size + fold_index * test_size
        test_start = train_end + gap
        test_end = min(test_start + test_size, sample_count)
        if test_start >= sample_count or test_end <= test_start:
            break
        splits.append(
            WalkForwardSplit(
                train_indices=tuple(range(train_end)),
                test_indices=tuple(range(test_start, test_end)),
            )
        )
    return tuple(splits)


def classification_metrics(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    threshold: float,
) -> ClassificationMetrics:
    """Compute probability and configured-threshold metrics for binary labels."""
    if not labels or len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have equal nonzero lengths")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("classification labels must be binary values 0 or 1")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in probabilities):
        raise ValueError("probabilities must be finite values between 0 and 1")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and between 0 and 1")

    has_both_classes = len(set(labels)) == 2
    predictions = [int(probability >= threshold) for probability in probabilities]
    true_positive = sum(
        actual == 1 and predicted == 1
        for actual, predicted in zip(labels, predictions, strict=True)
    )
    false_positive = sum(
        actual == 0 and predicted == 1
        for actual, predicted in zip(labels, predictions, strict=True)
    )
    false_negative = sum(
        actual == 1 and predicted == 0
        for actual, predicted in zip(labels, predictions, strict=True)
    )
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    return ClassificationMetrics(
        sample_count=len(labels),
        positive_rate=sum(labels) / len(labels),
        brier_score=float(brier_score_loss(labels, probabilities)),
        log_loss=float(log_loss(labels, probabilities, labels=[0, 1])),
        pr_auc=(
            float(average_precision_score(labels, probabilities)) if has_both_classes else None
        ),
        accuracy=sum(
            actual == predicted for actual, predicted in zip(labels, predictions, strict=True)
        )
        / len(labels),
        precision=precision,
        recall=recall,
        f1_score=(2.0 * precision * recall / (precision + recall) if precision + recall else 0.0),
    )


def _feature_matrix(features: Sequence[MarketFeatureRow]) -> list[list[float]]:
    if not features:
        return []
    names = tuple(sorted(features[0].values))
    if not names:
        raise ValueError("feature rows must contain at least one feature")
    matrix: list[list[float]] = []
    for feature in features:
        if tuple(sorted(feature.values)) != names:
            raise ValueError("all feature rows must have the same feature names")
        row = [float(feature.values[name]) for name in names]
        if any(not math.isfinite(value) for value in row):
            raise ValueError("features must be finite")
        matrix.append(row)
    return matrix


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def walk_forward_validate(
    features: Sequence[MarketFeatureRow],
    labels: Sequence[int],
    *,
    n_splits: int = 5,
    gap: int,
    classification_threshold: float,
    minimum_train_size: int | None = None,
    estimator: BaseEstimator | None = None,
) -> ValidationReport:
    """Fit/evaluate a binary classifier only on earlier samples in each fold.

    ``gap`` is required so callers must choose a purge for their label horizon.
    Set it to at least the forward-label horizon in samples when labels overlap.
    """
    if len(features) != len(labels):
        raise ValueError("features and labels must have equal lengths")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("validation labels must be binary values 0 or 1")
    timestamps = [feature.timestamp for feature in features]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:], strict=False)):
        raise ValueError("validation features must be chronological")
    if len(set(timestamps)) != len(timestamps):
        raise ValueError(
            "validation rows must have distinct timestamps; validate one instrument at a time"
        )
    if len({feature.feature_version for feature in features}) > 1:
        raise ValueError("validation rows must use a single feature version")

    base_estimator = (
        estimator
        if estimator is not None
        else LGBMClassifier(
            objective="binary",
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            n_jobs=2,
            random_state=0,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
    )
    estimator_name = f"{type(base_estimator).__module__}.{type(base_estimator).__qualname__}"
    splits = walk_forward_splits(
        len(features),
        n_splits=n_splits,
        gap=gap,
        minimum_train_size=minimum_train_size,
    )
    if not splits:
        return ValidationReport(
            folds=(),
            evaluated_folds=0,
            skipped_folds=0,
            mean_brier_score=None,
            mean_log_loss=None,
            mean_pr_auc=None,
            mean_baseline_brier_score=None,
            mean_baseline_log_loss=None,
            mean_baseline_pr_auc=None,
            message="insufficient_samples_for_requested_walk_forward_splits",
            estimator_name=estimator_name,
        )

    matrix = _feature_matrix(features)
    evaluations: list[FoldEvaluation] = []
    for split in splits:
        train_labels = [labels[index] for index in split.train_indices]
        fold_labels = [labels[index] for index in split.test_indices]
        baseline_probability = historical_baseline_probability(train_labels)
        baseline_metrics = classification_metrics(
            fold_labels,
            [baseline_probability] * len(fold_labels),
            threshold=classification_threshold,
        )
        if len(set(train_labels)) < 2:
            evaluations.append(
                FoldEvaluation(
                    split=split,
                    metrics=None,
                    baseline_metrics=baseline_metrics,
                    skipped_reason="training_fold_contains_only_one_class",
                )
            )
            continue
        fitted = clone(base_estimator)
        fitted.fit([matrix[index] for index in split.train_indices], train_labels)
        classes = list(fitted.classes_)
        if 1 not in classes:
            evaluations.append(
                FoldEvaluation(
                    split=split,
                    metrics=None,
                    baseline_metrics=baseline_metrics,
                    skipped_reason="fitted_estimator_has_no_positive_class",
                )
            )
            continue
        probabilities = fitted.predict_proba([matrix[index] for index in split.test_indices])
        positive_column = classes.index(1)
        positive_probabilities = [float(row[positive_column]) for row in probabilities]
        evaluations.append(
            FoldEvaluation(
                split=split,
                metrics=classification_metrics(
                    fold_labels,
                    positive_probabilities,
                    threshold=classification_threshold,
                ),
                baseline_metrics=baseline_metrics,
            )
        )

    successful = [evaluation.metrics for evaluation in evaluations if evaluation.metrics]
    baseline = [
        evaluation.baseline_metrics for evaluation in evaluations if evaluation.baseline_metrics
    ]
    return ValidationReport(
        folds=tuple(evaluations),
        evaluated_folds=len(successful),
        skipped_folds=len(evaluations) - len(successful),
        mean_brier_score=_mean([metric.brier_score for metric in successful]),
        mean_log_loss=_mean([metric.log_loss for metric in successful]),
        mean_pr_auc=_mean([metric.pr_auc for metric in successful if metric.pr_auc is not None]),
        mean_baseline_brier_score=_mean([metric.brier_score for metric in baseline]),
        mean_baseline_log_loss=_mean([metric.log_loss for metric in baseline]),
        mean_baseline_pr_auc=_mean(
            [metric.pr_auc for metric in baseline if metric.pr_auc is not None]
        ),
        estimator_name=estimator_name,
    )
