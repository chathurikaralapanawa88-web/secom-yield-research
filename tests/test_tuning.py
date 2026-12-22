import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from yieldpred.evaluation import chronological_folds
from yieldpred.tuning import (
    model_parameters,
    out_of_fold_scores,
    selected_configuration,
    tune_logistic_regression,
)


def make_runs(n_runs: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    y = (np.arange(n_runs) % 5 == 0).astype(int)
    return pd.DataFrame({
        "run_id": np.arange(n_runs),
        "timestamp": pd.date_range("2008-07-19", periods=n_runs, freq="h"),
        "y": y,
        "signal": y + rng.normal(0, 0.8, n_runs),
        "noise": rng.normal(0, 1, n_runs),
        "constant": 1.0,
        "empty": np.nan,
    })


@pytest.fixture(scope="module")
def grid() -> pd.DataFrame:
    return tune_logistic_regression(make_runs())


def test_grid_covers_twenty_configurations(grid):
    assert len(grid) == 20
    assert set(grid["penalty"]) == {"L1", "L2"}
    assert set(grid["l1_ratio"]) == {0.0, 1.0}
    assert (grid["eligible"] == (grid["constant_folds"] == 0)).all()


def test_strong_l1_penalty_gives_constant_scores_and_is_excluded(grid):
    strongest_l1 = grid[(grid["alpha"] == 100.0) & (grid["penalty"] == "L1")]
    assert (strongest_l1["constant_folds"] > 0).all()
    assert not strongest_l1["eligible"].any()
    assert selected_configuration(grid)["eligible"]


def test_selection_skips_a_higher_scoring_constant_configuration():
    results = pd.DataFrame({
        "alpha": [31.6, 0.1, 1.0],
        "penalty": ["L1", "L2", "L2"],
        "l1_ratio": [1.0, 0.0, 0.0],
        "class_weight": ["unweighted", "balanced", "balanced"],
        "mean_auc": [0.63, 0.59, 0.58],
        "constant_folds": [3, 0, 0],
        "eligible": [False, True, True],
    })
    selected = selected_configuration(results)

    assert selected["alpha"] == 0.1
    expected = {"alpha": 0.1, "l1_ratio": 0.0, "class_weight": "balanced"}
    assert model_parameters(selected) == expected
    assert model_parameters(results.iloc[0])["class_weight"] is None


def test_selection_fails_when_no_configuration_is_eligible():
    results = pd.DataFrame({"alpha": [1.0], "mean_auc": [0.5], "eligible": [False]})
    with pytest.raises(ValueError):
        selected_configuration(results)


def test_out_of_fold_scores_reproduce_grid_fold_aucs(grid):
    runs = make_runs()
    folds = chronological_folds(runs)
    selected = selected_configuration(grid)
    oof = out_of_fold_scores(runs, folds, model_parameters(selected))

    assert oof["run_id"].is_unique
    for fold, rows in oof.groupby("fold"):
        assert roc_auc_score(rows["y"], rows["score"]) == pytest.approx(selected[f"fold_{fold}"])


def test_out_of_fold_scores_ignore_later_runs():
    runs = make_runs()
    folds = chronological_folds(runs)
    parameters = {"alpha": 1.0, "l1_ratio": 0.0, "class_weight": "balanced"}
    first_fold_end = folds[0][1].max()

    changed = runs.copy()
    changed.loc[first_fold_end + 1:, ["signal", "noise"]] = 1e6

    original = out_of_fold_scores(runs, folds, parameters)
    perturbed = out_of_fold_scores(changed, folds, parameters)
    first = original["fold"] == 1
    np.testing.assert_allclose(original.loc[first, "score"], perturbed.loc[first, "score"])
