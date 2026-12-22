import math

import pytest

from yieldpred.evaluation import binary_metrics, majority_baseline


def test_majority_baseline_on_imbalanced_labels():
    y_true = [0] * 9 + [1]
    metrics = binary_metrics(y_true, majority_baseline(len(y_true)))

    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (9, 0, 1, 0)
    assert metrics["accuracy"] == 0.9
    assert metrics["fail_recall"] == 0
    assert metrics["false_positive_rate"] == 0
    assert metrics["false_negative_rate"] == 1
    assert metrics["balanced_error_rate"] == 0.5


def test_metrics_for_a_mixed_prediction():
    y_true = [0, 0, 0, 0, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 0]
    metrics = binary_metrics(y_true, y_pred)

    assert metrics["false_positive_rate"] == 0.25
    assert metrics["false_negative_rate"] == 0.5
    assert metrics["balanced_error_rate"] == pytest.approx(0.375)
    assert metrics["fail_recall"] == 0.5


def test_recall_is_undefined_without_failures():
    metrics = binary_metrics([0, 0], [0, 0])
    assert math.isnan(metrics["fail_recall"])
