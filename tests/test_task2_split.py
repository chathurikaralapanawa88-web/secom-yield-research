import numpy as np
import pandas as pd
import pytest

from yieldpred.data import split_features_target
from yieldpred.evaluation import chronological_folds, chronological_split, fold_summary


def make_runs(n_runs: int = 120, fail_every: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = (np.arange(n_runs) % fail_every == 0).astype(int)
    return pd.DataFrame({
        "run_id": np.arange(n_runs),
        "timestamp": pd.date_range("2008-07-19", periods=n_runs, freq="h"),
        "y": y,
        "f000": y + rng.normal(0, 0.5, n_runs),
        "f001": rng.normal(0, 1, n_runs),
    })


def test_split_is_seventy_percent_and_chronological():
    runs = make_runs(100)
    train, test = chronological_split(runs)

    assert (len(train), len(test)) == (70, 30)
    assert train["timestamp"].max() < test["timestamp"].min()
    assert set(train["run_id"]).isdisjoint(test["run_id"])


def test_split_moves_boundary_past_tied_timestamps():
    runs = make_runs(10)
    runs.loc[6:8, "timestamp"] = runs.loc[6, "timestamp"]
    train, test = chronological_split(runs)

    assert len(train) == 9
    assert train["timestamp"].max() < test["timestamp"].min()


def test_split_rejects_unsorted_timestamps():
    runs = make_runs(10).iloc[::-1]
    with pytest.raises(ValueError, match="chronological"):
        chronological_split(runs)


def test_features_and_target_exclude_metadata():
    X, y = split_features_target(make_runs(10))

    assert list(X.columns) == ["f000", "f001"]
    assert y.name == "y"
    assert len(X) == len(y) == 10


def test_folds_expand_forward_without_overlap():
    runs = make_runs(120)
    folds = chronological_folds(runs)
    summary = fold_summary(runs, folds)

    assert len(folds) == 5
    assert summary["train_before_validation"].all()
    assert (summary["shared_run_ids"] == 0).all()
    assert summary["train_runs"].is_monotonic_increasing
    for train_idx, val_idx in folds:
        assert train_idx.max() < val_idx.min()


def test_folds_drop_training_runs_tied_with_validation_start():
    runs = make_runs(120)
    folds_before = chronological_folds(runs)
    first_val = folds_before[0][1][0]
    runs.loc[first_val - 1, "timestamp"] = runs.loc[first_val, "timestamp"]

    train_idx, val_idx = chronological_folds(runs)[0]

    assert first_val - 1 not in train_idx
    assert runs["timestamp"].iloc[train_idx].max() < runs["timestamp"].iloc[val_idx].min()
