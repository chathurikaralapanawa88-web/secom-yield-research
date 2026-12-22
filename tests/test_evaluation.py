import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score, roc_curve

from yieldpred.evaluation import (
    binary_metrics,
    candidate_thresholds,
    choose_model_by_cv,
    clopper_pearson,
    evaluate_scores,
    majority_baseline,
    minimum_ber_threshold,
    paired_bootstrap_auc,
    paired_fold_difference,
    percentile_interval,
    predict_at_threshold,
    stratified_bootstrap,
    threshold_at_fpr,
)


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


def test_evaluate_scores_reports_auc_precision_and_counts():
    y_true = [0, 0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.8, 0.9, 0.4]
    metrics = evaluate_scores(y_true, scores, threshold=0.5)

    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (1, 1, 1, 3)
    assert metrics["precision"] == 0.5
    assert metrics["failures_detected"] == 1
    assert metrics["failures_missed"] == 1
    assert metrics["balanced_error_rate"] == pytest.approx(0.5 * (0.25 + 0.5))
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(y_true, scores))


def test_precision_is_undefined_without_alarms():
    metrics = evaluate_scores([0, 1, 0], [0.1, 0.2, 0.3], threshold=np.inf)
    assert metrics["tp"] + metrics["fp"] == 0
    assert math.isnan(metrics["precision"])


def test_constant_scores_have_chance_auc():
    metrics = evaluate_scores([0, 1, 0, 1], [0.3] * 4, threshold=0.5)
    assert metrics["roc_auc"] == 0.5


def test_tied_scores_are_always_classified_together():
    scores = [0.2, 0.5, 0.5, 0.5, 0.9]
    assert list(predict_at_threshold(scores, 0.5)) == [0, 1, 1, 1, 1]
    assert list(candidate_thresholds(scores)) == [0.2, 0.5, 0.9, np.inf]


def test_threshold_at_fpr_respects_budget_with_ties():
    y_true = [0] * 20 + [1] * 4
    scores = list(np.linspace(0, 0.5, 18)) + [0.8, 0.8] + [0.8, 0.95, 0.3, 0.1]
    threshold = threshold_at_fpr(y_true, scores, max_fpr=0.05)
    metrics = evaluate_scores(y_true, scores, threshold)

    assert threshold == 0.95
    assert metrics["false_positive_rate"] <= 0.05
    assert metrics["tp"] == 1


def test_threshold_at_fpr_matches_best_roc_point():
    rng = np.random.default_rng(0)
    y_true = np.r_[np.zeros(200, int), np.ones(20, int)]
    scores = np.round(np.r_[rng.normal(0, 1, 200), rng.normal(1, 1, 20)], 1)

    metrics = evaluate_scores(y_true, scores, threshold_at_fpr(y_true, scores))
    fpr, tpr, _ = roc_curve(y_true, scores, drop_intermediate=False)

    assert metrics["false_positive_rate"] <= 0.05
    assert metrics["fail_recall"] == pytest.approx(tpr[fpr <= 0.05].max())


def test_threshold_at_fpr_can_mean_no_alarms():
    y_true = [0, 0, 1]
    scores = [0.9, 0.8, 0.1]
    assert threshold_at_fpr(y_true, scores, max_fpr=0.05) == np.inf


def test_minimum_ber_threshold_finds_the_best_cut():
    y_true = [0, 0, 0, 1, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    threshold = minimum_ber_threshold(y_true, scores)
    best = min(
        evaluate_scores(y_true, scores, t)["balanced_error_rate"]
        for t in candidate_thresholds(scores)
    )

    assert threshold == 0.4
    chosen = evaluate_scores(y_true, scores, threshold)
    assert chosen["balanced_error_rate"] == pytest.approx(best)


def test_minimum_ber_ties_prefer_the_higher_threshold():
    # Thresholds 0.2 and 0.4 both give BER 0.25; 0.4 raises fewer false alarms.
    assert minimum_ber_threshold([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4]) == 0.4


def test_threshold_selection_needs_both_classes():
    with pytest.raises(ValueError):
        minimum_ber_threshold([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError):
        threshold_at_fpr([1, 1], [0.1, 0.2])


def test_clopper_pearson_known_values():
    lower, upper = clopper_pearson(0, 26)
    assert lower == 0.0
    assert upper == pytest.approx(1 - 0.025 ** (1 / 26))

    lower, upper = clopper_pearson(26, 26)
    assert lower == pytest.approx(0.025 ** (1 / 26))
    assert upper == 1.0

    lower, upper = clopper_pearson(5, 20)
    assert lower < 5 / 20 < upper
    assert (lower, upper) == pytest.approx((0.0866, 0.4910), abs=1e-4)


def test_stratified_bootstrap_keeps_class_counts_and_is_reproducible():
    rng = np.random.default_rng(0)
    y_true = np.r_[np.zeros(60, int), np.ones(6, int)]
    scores = np.r_[rng.normal(0, 1, 60), rng.normal(1, 1, 6)]

    first = stratified_bootstrap(y_true, scores, threshold=0.5, n_resamples=200, seed=3)
    second = stratified_bootstrap(y_true, scores, threshold=0.5, n_resamples=200, seed=3)

    assert len(first) == 200
    assert first.equals(second)
    assert np.isin(first["fail_recall"] * 6, np.arange(7)).all()
    lower, upper = percentile_interval(first["roc_auc"])
    assert lower <= roc_auc_score(y_true, scores) <= upper


def test_paired_fold_difference_uses_fold_pairs():
    result = paired_fold_difference([0.6, 0.7, 0.8], [0.5, 0.5, 0.5])
    assert result["mean_difference"] == pytest.approx(0.2)
    assert result["standard_error"] == pytest.approx(0.1 / math.sqrt(3))
    with pytest.raises(ValueError):
        paired_fold_difference([0.6], [0.5])


def _cv_summary(candidate_folds):
    reference_folds = [0.50, 0.55, 0.60, 0.65, 0.70]
    rows = []
    for family, folds in [
        ("logistic_regression", reference_folds),
        ("random_forest", candidate_folds),
    ]:
        rows.append({
            "family": family,
            "mean_auc": float(np.mean(folds)),
            **{f"fold_{i}": value for i, value in enumerate(folds, 1)},
        })
    return pd.DataFrame(rows)


def test_model_choice_keeps_leader_with_consistent_improvement():
    choice = choose_model_by_cv(_cv_summary([0.60, 0.66, 0.70, 0.74, 0.81]))
    assert choice["leader_family"] == "random_forest"
    assert choice["selected_family"] == "random_forest"


def test_model_choice_keeps_reference_when_gain_is_within_one_standard_error():
    choice = choose_model_by_cv(_cv_summary([0.30, 0.80, 0.40, 0.90, 0.70]))
    assert choice["leader_family"] == "random_forest"
    assert choice["mean_difference"] <= choice["standard_error"]
    assert choice["selected_family"] == "logistic_regression"


def test_model_choice_when_reference_leads():
    choice = choose_model_by_cv(_cv_summary([0.4] * 5))
    assert choice["selected_family"] == "logistic_regression"


def test_paired_bootstrap_scores_models_on_identical_resamples():
    rng = np.random.default_rng(0)
    y_true = np.r_[np.zeros(80, int), np.ones(8, int)]
    good = np.r_[rng.normal(0, 1, 80), rng.normal(2, 1, 8)]
    scores = {"reference": good, "copy": good.copy(), "reversed": -good}

    boot = paired_bootstrap_auc(y_true, scores, n_resamples=300, seed=1)

    assert len(boot) == 300
    np.testing.assert_allclose(boot["reference"], boot["copy"])
    np.testing.assert_allclose(boot["reference"] + boot["reversed"], 1.0)
    assert boot.equals(paired_bootstrap_auc(y_true, scores, n_resamples=300, seed=1))


def test_both_bootstraps_draw_the_same_stratified_resamples():
    rng = np.random.default_rng(0)
    y_true = np.r_[np.zeros(50, int), np.ones(5, int)]
    scores = np.r_[rng.normal(0, 1, 50), rng.normal(1, 1, 5)]

    single = stratified_bootstrap(y_true, scores, threshold=0.5, n_resamples=100, seed=4)
    paired = paired_bootstrap_auc(y_true, {"model": scores}, n_resamples=100, seed=4)

    np.testing.assert_array_equal(single["roc_auc"], paired["model"])
