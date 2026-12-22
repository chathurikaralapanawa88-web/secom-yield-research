import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from yieldpred.data import split_features_target
from yieldpred.evaluation import chronological_folds
from yieldpred.models import build_model, default_threshold, model_scores
from yieldpred.tuning import (
    TASK2_LOGISTIC_PARAMETERS,
    TASK3_SEARCH_SPACES,
    evaluate_configuration,
    out_of_fold_scores,
    parameter_grid,
    select_within_family,
    tune_model,
)

FAST_PARAMETERS = {
    "logistic_regression": TASK2_LOGISTIC_PARAMETERS,
    "random_forest": {"n_estimators": 25, "max_depth": 4},
    "hist_gradient_boosting": {"max_iter": 20, "min_samples_leaf": 5},
    "rbf_svm": {"k_features": 2},
}


def make_runs(n_runs: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    y = (np.arange(n_runs) % 6 == 0).astype(int)
    signal = 2.0 * y + rng.normal(0, 1, n_runs)
    signal[rng.choice(n_runs, 15, replace=False)] = np.nan
    return pd.DataFrame({
        "run_id": np.arange(n_runs),
        "timestamp": pd.date_range("2008-07-19", periods=n_runs, freq="h"),
        "y": y,
        "signal": signal,
        "noise_a": rng.normal(0, 1, n_runs),
        "noise_b": rng.normal(0, 1, n_runs),
        "constant": 3.0,
        "empty": np.nan,
    })


@pytest.mark.parametrize("family", list(FAST_PARAMETERS))
def test_every_family_fits_with_missing_values_and_scores_each_run(family):
    X, y = split_features_target(make_runs())
    model = build_model(family, **FAST_PARAMETERS[family]).fit(X, y)
    scores = model_scores(model, X)

    assert scores.shape == (len(X),)
    assert np.isfinite(scores).all()
    assert np.unique(scores).size > 1


def test_builders_use_the_intended_estimators_and_settings():
    forest = build_model("random_forest")
    boosting = build_model("hist_gradient_boosting")
    svm = build_model("rbf_svm")

    assert isinstance(forest[-1], RandomForestClassifier)
    assert "scaler" not in forest.named_steps
    assert isinstance(boosting[-1], HistGradientBoostingClassifier)
    assert boosting[-1].early_stopping is False
    assert "imputer" not in boosting.named_steps
    assert isinstance(svm[-1], SVC) and svm[-1].kernel == "rbf"


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="Unknown model family"):
        build_model("naive_bayes")


def test_svm_scores_are_decision_values_with_zero_default_threshold():
    X, y = split_features_target(make_runs())
    model = build_model("rbf_svm", **FAST_PARAMETERS["rbf_svm"]).fit(X, y)

    np.testing.assert_allclose(model_scores(model, X), model.decision_function(X))
    assert default_threshold("rbf_svm") == 0.0
    assert default_threshold("random_forest") == 0.5


def test_metadata_never_reaches_the_models():
    X, y = split_features_target(make_runs())
    parameters = FAST_PARAMETERS["hist_gradient_boosting"]
    model = build_model("hist_gradient_boosting", **parameters).fit(X, y)

    assert not {"run_id", "timestamp", "y"} & set(X.columns)
    assert model["filter"].columns_ == ["signal", "noise_a", "noise_b"]


def selected_features(model) -> list[str]:
    columns = model["preprocessing"]["filter"].columns_
    return [name for name, kept in zip(columns, model["selector"].get_support()) if kept]


def test_svm_feature_selection_is_learned_from_training_rows_only():
    X, y = split_features_target(make_runs())
    # noise_a becomes a perfect predictor only in the later, held-out rows.
    X.loc[100:, "noise_a"] = y.iloc[100:] * 100.0

    on_training_rows = build_model("rbf_svm", k_features=1).fit(X.iloc[:100], y.iloc[:100])
    on_all_rows = build_model("rbf_svm", k_features=1).fit(X, y)

    assert selected_features(on_training_rows) == ["signal"]
    assert selected_features(on_all_rows) == ["noise_a"]


def test_balanced_class_weight_reaches_each_estimator():
    for family in ["random_forest", "hist_gradient_boosting", "rbf_svm"]:
        assert build_model(family, class_weight="balanced")[-1].class_weight == "balanced"
        assert build_model(family, class_weight=None)[-1].class_weight is None


def test_random_forest_is_deterministic():
    X, y = split_features_target(make_runs())
    first = model_scores(build_model("random_forest", n_estimators=25).fit(X, y), X)
    second = model_scores(build_model("random_forest", n_estimators=25).fit(X, y), X)
    np.testing.assert_array_equal(first, second)


def test_parameter_grid_expands_every_combination_in_order():
    grid = parameter_grid({"a": [1, 2], "b": ["x", "y", "z"]})
    assert len(grid) == 6
    assert grid[0] == {"a": 1, "b": "x"}
    assert grid[-1] == {"a": 2, "b": "z"}
    assert len(parameter_grid(TASK3_SEARCH_SPACES["rbf_svm"])) == 24


def test_generic_tuner_matches_logistic_out_of_fold_scores():
    runs = make_runs()
    folds = chronological_folds(runs)
    result = evaluate_configuration(
        runs, folds, "logistic_regression", TASK2_LOGISTIC_PARAMETERS
    )
    oof = out_of_fold_scores(runs, folds, TASK2_LOGISTIC_PARAMETERS)

    for fold, rows in oof.groupby("fold"):
        assert result[f"fold_{fold}"] == pytest.approx(roc_auc_score(rows["y"], rows["score"]))


def test_constant_scores_are_counted_and_make_a_configuration_ineligible():
    runs = make_runs()
    folds = chronological_folds(runs)
    search_space = {"max_iter": [5], "min_samples_leaf": [1000, 5]}
    results = tune_model(runs, folds, "hist_gradient_boosting", search_space)

    assert results.loc[0, "constant_folds"] == 5
    assert not results.loc[0, "eligible"]
    assert results.loc[0, "mean_auc"] == 0.5
    assert select_within_family(results)["config_id"] == 1


def test_within_family_ties_prefer_lower_spread_then_earlier_config():
    results = pd.DataFrame({
        "config_id": [0, 1, 2, 3],
        "mean_auc": [0.60, 0.60, 0.60, 0.70],
        "std_auc": [0.10, 0.05, 0.05, 0.01],
        "eligible": [True, True, True, False],
    })
    assert select_within_family(results)["config_id"] == 1
