from datetime import UTC, datetime, timedelta

import pytest
from sklearn.linear_model import LogisticRegression

from geotrade.market.features import MarketFeatureRow
from geotrade.risk.validation import (
    classification_metrics,
    walk_forward_splits,
    walk_forward_validate,
)


def rows(count: int) -> list[MarketFeatureRow]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        MarketFeatureRow(
            instrument="GOLD",
            timestamp=start + timedelta(days=index),
            values={"lagged_return": float(index % 7), "volatility": float(index % 5)},
            feature_version="features-v1",
        )
        for index in range(count)
    ]


def test_walk_forward_splits_are_chronological_and_purged():
    splits = walk_forward_splits(100, n_splits=3, gap=5, minimum_train_size=30)
    assert len(splits) == 3
    for split in splits:
        assert max(split.train_indices) < min(split.test_indices)
        assert min(split.test_indices) - max(split.train_indices) - 1 == 5


def test_insufficient_samples_return_an_explicit_empty_report():
    report = walk_forward_validate(
        rows(4),
        [0, 1, 0, 1],
        n_splits=5,
        gap=1,
        classification_threshold=0.5,
    )
    assert report.evaluated_folds == 0
    assert report.message == "insufficient_samples_for_requested_walk_forward_splits"
    assert report.mean_brier_score is None
    assert report.estimator_name == "lightgbm.sklearn.LGBMClassifier"


def test_single_class_test_metrics_are_safe_and_pr_auc_is_undefined():
    metrics = classification_metrics([0, 0, 0], [0.1, 0.4, 0.2], threshold=0.5)
    assert metrics.brier_score >= 0.0
    assert metrics.log_loss >= 0.0
    assert metrics.pr_auc is None
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0


def test_classification_metrics_include_thresholded_classification_scores():
    metrics = classification_metrics(
        [0, 1, 1, 0],
        [0.2, 0.8, 0.4, 0.7],
        threshold=0.5,
    )
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1_score == pytest.approx(0.5)


def test_walk_forward_model_is_fitted_only_on_prior_rows():
    features = rows(80)
    labels = [index % 2 for index in range(80)]
    report = walk_forward_validate(
        features,
        labels,
        n_splits=3,
        gap=4,
        classification_threshold=0.5,
        minimum_train_size=30,
    )
    assert report.evaluated_folds == 3
    assert report.skipped_folds == 0
    assert report.mean_brier_score is not None
    assert report.mean_log_loss is not None
    assert report.mean_pr_auc is not None
    assert report.mean_baseline_brier_score is not None
    assert report.mean_baseline_log_loss is not None
    assert report.mean_baseline_pr_auc is not None
    assert report.estimator_name == "lightgbm.sklearn.LGBMClassifier"
    for fold in report.folds:
        assert max(fold.split.train_indices) + 4 < min(fold.split.test_indices)


def test_logistic_regression_is_only_used_when_explicitly_requested():
    report = walk_forward_validate(
        rows(80),
        [index % 2 for index in range(80)],
        n_splits=2,
        gap=2,
        classification_threshold=0.5,
        minimum_train_size=30,
        estimator=LogisticRegression(max_iter=1000, random_state=0),
    )
    assert report.estimator_name == "sklearn.linear_model._logistic.LogisticRegression"


def test_invalid_probabilities_and_out_of_order_rows_are_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        classification_metrics([0], [1.5], threshold=0.5)
    with pytest.raises(ValueError, match="chronological"):
        walk_forward_validate(
            rows(2)[::-1],
            [0, 1],
            gap=1,
            classification_threshold=0.5,
        )


def test_duplicate_timestamps_are_not_split_across_training_and_test():
    features = rows(3)
    duplicated = features[:1] + [features[1], features[1]]
    with pytest.raises(ValueError, match="distinct timestamps"):
        walk_forward_validate(
            duplicated,
            [0, 1, 0],
            n_splits=1,
            gap=1,
            classification_threshold=0.5,
        )
