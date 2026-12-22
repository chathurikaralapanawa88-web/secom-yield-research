import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score

from yieldpred.data import feature_columns, split_features_target
from yieldpred.evaluation import (
    _stratified_resamples,
    chronological_folds,
    chronological_split,
    minimum_ber_threshold,
)
from yieldpred.leakage import (
    bootstrap_top_sensors,
    evaluate_split,
    preprocess_before_split,
    random_folds,
    random_split,
    scaled_logistic_model,
    selection_frequency,
    sensor_importance,
    summarise_seeds,
    top_sensors,
    train_only_selection_model,
)
from yieldpred.models import build_logistic_model
from yieldpred.preprocessing import FeatureFilter
from yieldpred.tuning import TASK2_LOGISTIC_PARAMETERS, out_of_fold_scores

PARAMETERS = TASK2_LOGISTIC_PARAMETERS


def make_runs(n_runs: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    y = (np.arange(n_runs) % 5 == 0).astype(int)
    signal = y + rng.normal(0, 1, n_runs)
    signal[rng.choice(n_runs, 20, replace=False)] = np.nan
    late = rng.normal(0, 1, n_runs)
    late[140:] += 6.0 * y[140:]
    return pd.DataFrame({
        "run_id": np.arange(n_runs),
        "timestamp": pd.date_range("2008-07-19", periods=n_runs, freq="h"),
        "y": y,
        "signal": signal,
        "late": late,
        **{f"noise_{i}": rng.normal(0, 1, n_runs) for i in range(4)},
        "constant": 1.0,
        "empty": np.nan,
    })


def test_random_split_is_stratified_disjoint_and_complete():
    runs = make_runs()
    train, test = random_split(runs, seed=0)

    assert (len(train), len(test)) == (140, 60)
    assert (int(train["y"].sum()), int(test["y"].sum())) == (28, 12)
    assert set(train["run_id"]).isdisjoint(test["run_id"])
    assert set(train["run_id"]) | set(test["run_id"]) == set(runs["run_id"])
    assert test["timestamp"].min() < train["timestamp"].max()


def test_random_split_and_folds_follow_the_seed():
    runs = make_runs()
    first, _ = random_split(runs, seed=1)
    again, _ = random_split(runs, seed=1)
    other, _ = random_split(runs, seed=2)

    assert first["run_id"].tolist() == again["run_id"].tolist()
    assert first["run_id"].tolist() != other["run_id"].tolist()

    folds = random_folds(first, seed=1)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, random_folds(first, seed=1)))
    validation_rows = np.sort(np.concatenate([val_idx for _, val_idx in folds]))
    np.testing.assert_array_equal(validation_rows, np.arange(len(first)))


def test_evaluation_thresholds_match_the_task2_out_of_fold_code():
    train, test = chronological_split(make_runs())
    folds = chronological_folds(train)
    result, _ = evaluate_split(train, test, folds, build_logistic_model(**PARAMETERS), seed=0)

    oof = out_of_fold_scores(train, folds, PARAMETERS)
    assert result["threshold"] == minimum_ber_threshold(oof["y"], oof["score"])
    assert result["validation_auc"] == roc_auc_score(oof["y"], oof["score"])
    assert (result["train_runs"], result["test_runs"]) == (140, 60)
    assert result["failures_detected"] + result["failures_missed"] == result["test_fails"]


def test_correct_condition_ignores_test_features_and_labels():
    train, test = chronological_split(make_runs())
    folds = chronological_folds(train)
    model = build_logistic_model(**PARAMETERS)
    result, scores = evaluate_split(train, test, folds, model, seed=0)

    changed = test.copy()
    changed["signal"] = np.nan
    changed["y"] = 1 - changed["y"]
    changed_result, changed_scores = evaluate_split(train, changed, folds, model, seed=0)

    assert changed_result["threshold"] == result["threshold"]
    assert not np.array_equal(changed_scores, scores)


def test_global_imputation_uses_test_period_values():
    runs = make_runs()
    original = runs.copy()
    leaky = preprocess_before_split(runs)
    train, _ = chronological_split(runs)
    missing_in_train = train.index[train["signal"].isna()]

    assert runs.equals(original)
    assert leaky["run_id"].tolist() == runs["run_id"].tolist()
    assert (leaky.loc[missing_in_train, "signal"] == runs["signal"].median()).all()
    assert runs["signal"].median() != train["signal"].median()

    shifted = runs.copy()
    shifted.loc[140:, "signal"] += 100.0
    assert not preprocess_before_split(shifted).loc[missing_in_train, "signal"].equals(
        leaky.loc[missing_in_train, "signal"]
    )


def test_global_filter_keeps_a_sensor_that_varies_only_in_the_test_period():
    runs = make_runs()
    runs["test_only"] = np.where(runs.index >= 140, runs["noise_0"], 2.0)
    train, _ = chronological_split(runs)

    assert "test_only" in preprocess_before_split(runs, filter_features=True).columns
    assert "test_only" not in FeatureFilter().fit(train[feature_columns(train)]).columns_
    assert "empty" not in preprocess_before_split(runs, filter_features=True).columns


def test_leaky_selection_uses_test_labels_but_the_control_does_not():
    runs = make_runs()
    shuffled = runs.copy()
    rng = np.random.default_rng(99)
    shuffled.loc[140:, "y"] = rng.permutation(shuffled.loc[140:, "y"].to_numpy())

    assert feature_columns(preprocess_before_split(runs, True, k_features=1)) == ["late"]
    assert feature_columns(preprocess_before_split(shuffled, True, k_features=1)) == ["signal"]

    train, test = chronological_split(runs)
    _, shuffled_test = chronological_split(shuffled)
    folds = chronological_folds(train)
    control = train_only_selection_model(PARAMETERS, k_features=1)
    result, scores = evaluate_split(train, test, folds, control, seed=0)
    shuffled_result, shuffled_scores = evaluate_split(train, shuffled_test, folds, control, seed=0)

    assert shuffled_result["threshold"] == result["threshold"]
    np.testing.assert_array_equal(shuffled_scores, scores)
    fitted = control.fit(*split_features_target(train))
    kept = fitted.named_steps["filter"].columns_
    chosen = np.array(kept)[fitted.named_steps["selector"].get_support()]
    assert list(chosen) == ["signal"]


def test_control_and_leaky_models_share_method_and_hyperparameters():
    control = train_only_selection_model(PARAMETERS, k_features=40)
    scaled = scaled_logistic_model(PARAMETERS)
    reference = build_logistic_model(**PARAMETERS).named_steps["classifier"].get_params()

    assert list(control.named_steps) == ["filter", "imputer", "selector", "scaler", "classifier"]
    assert control.named_steps["selector"].k == 40
    assert control.named_steps["selector"].score_func is f_classif
    assert list(scaled.named_steps) == ["scaler", "classifier"]
    assert control.named_steps["classifier"].get_params() == reference
    assert scaled.named_steps["classifier"].get_params() == reference


def test_chronological_result_does_not_depend_on_the_seed():
    train, test = chronological_split(make_runs())
    folds = chronological_folds(train)
    model = build_logistic_model(**PARAMETERS)
    seed_0, scores_0 = evaluate_split(train, test, folds, model, seed=0)
    seed_3, scores_3 = evaluate_split(train, test, folds, model, seed=3)
    assert seed_0 == seed_3
    np.testing.assert_array_equal(scores_0, scores_3)


def test_summarise_seeds_reports_mean_spread_and_signed_differences():
    results = pd.DataFrame({
        "condition": ["reference"] * 2 + ["better"] * 2 + ["worse"] * 2,
        "seed": [0, 1] * 3,
        "roc_auc": [0.5, 0.5, 0.6, 0.7, 0.45, 0.45],
        "balanced_error_rate": [0.5, 0.5, 0.4, 0.3, 0.55, 0.55],
        "fail_recall": [0.1, 0.1, 0.3, 0.5, 0.0, 0.0],
        "false_positive_rate": [0.1] * 6,
        "retrospective_recall_fpr5": [0.0] * 6,
    })
    summary = summarise_seeds(results, reference="reference").set_index("condition")

    assert summary.loc["reference", "sd_auc"] == 0
    assert summary.loc["better", "mean_auc"] == pytest.approx(0.65)
    assert summary.loc["better", "sd_auc"] == pytest.approx(np.std([0.6, 0.7], ddof=1))
    assert (summary.loc["better", "min_auc"], summary.loc["better", "max_auc"]) == (0.6, 0.7)
    assert summary.loc["better", "auc_change"] == pytest.approx(0.15)
    assert summary.loc["better", "ber_improvement"] == pytest.approx(0.15)
    assert summary.loc["worse", "auc_change"] == pytest.approx(-0.05)
    assert summary.loc["worse", "ber_improvement"] == pytest.approx(-0.05)
    assert summary.loc["reference", "auc_change"] == 0


def test_sensor_importance_maps_coefficients_to_sensor_names():
    X, y = split_features_target(make_runs())
    model = build_logistic_model(**PARAMETERS).fit(X, y)
    importance = sensor_importance(model, list(X.columns))
    kept = model.named_steps["preprocessing"].named_steps["filter"].columns_

    assert list(importance.index) == list(X.columns)
    assert importance["constant"] == 0 and importance["empty"] == 0
    np.testing.assert_array_equal(
        importance[kept].to_numpy(), np.abs(model.named_steps["classifier"].coef_[0])
    )


def test_top_sensors_ranks_by_importance_then_sensor_id():
    importance = pd.Series({"f010": 0.5, "f003": 2.0, "f007": 2.0, "f001": 0.5, "f002": 0.1})
    assert top_sensors(importance, n_top=4) == ["f003", "f007", "f001", "f010"]


def test_bootstrap_samples_keep_class_counts_and_are_reproducible():
    train, _ = chronological_split(make_runs())
    y = train["y"].to_numpy()
    for idx in _stratified_resamples(y, 5, seed=1):
        assert len(idx) == len(y) and y[idx].sum() == y.sum()

    first = bootstrap_top_sensors(train, PARAMETERS, n_samples=3, n_top=2, seed=1)
    assert first.equals(bootstrap_top_sensors(train, PARAMETERS, n_samples=3, n_top=2, seed=1))
    assert first["sample"].tolist() == [1, 1, 2, 2, 3, 3]
    assert first["rank"].tolist() == [1, 2] * 3
    assert first.groupby("sample")["abs_coefficient"].is_monotonic_decreasing.all()


def test_selection_frequency_counts_each_sensor_over_samples():
    top_table = pd.DataFrame({
        "sample": [1, 1, 2, 2, 3, 3, 4, 4],
        "sensor": ["f002", "f001", "f001", "f005", "f001", "f002", "f003", "f001"],
    })
    table = selection_frequency(top_table, n_samples=4)

    assert table["sensor"].tolist() == ["f001", "f002", "f003", "f005"]
    assert table["count"].tolist() == [4, 2, 1, 1]
    assert table["frequency"].tolist() == [1.0, 0.5, 0.25, 0.25]
    assert table["percent"].tolist() == [100.0, 50.0, 25.0, 25.0]
