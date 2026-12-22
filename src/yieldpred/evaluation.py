import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from yieldpred import SEED


def majority_baseline(n_runs: int) -> np.ndarray:
    return np.zeros(n_runs, dtype=int)


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator > 0 else float("nan")


def binary_metrics(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)

    false_positive_rate = _rate(fp, fp + tn)
    false_negative_rate = _rate(fn, fn + tp)
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": _rate(tp + tn, tn + fp + fn + tp),
        "fail_recall": _rate(tp, tp + fn),
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "balanced_error_rate": 0.5 * (false_positive_rate + false_negative_rate),
    }

def chronological_split(
    df: pd.DataFrame,
    ##70% training change
    train_fraction: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")

    timestamps = df["timestamp"]

    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be complete and chronological")

    split_index = int(len(df) * train_fraction)

    if split_index == 0:
        raise ValueError("Not enough rows for training")

    while (
        split_index < len(df)
        and timestamps.iloc[split_index - 1] == timestamps.iloc[split_index]
    ):
        split_index += 1

    if split_index == len(df):
        raise ValueError("No test rows remain after adjusting the split")

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    return train, test

def chronological_folds(
    train: pd.DataFrame,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    timestamps = train["timestamp"]

    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be complete and chronological")

    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds = []

    for train_idx, val_idx in splitter.split(train):
        # Prevent identical timestamps from crossing the fold boundary.
        val_start = timestamps.iloc[val_idx[0]]
        train_idx = train_idx[
            timestamps.iloc[train_idx].to_numpy() < val_start
        ]

        if train["y"].iloc[train_idx].nunique() < 2:
            raise ValueError("Training fold must contain both classes")

        if train["y"].iloc[val_idx].nunique() < 2:
            raise ValueError("Validation fold must contain both classes")

        folds.append((train_idx, val_idx))

    return folds


def fold_summary(train: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for number, (train_idx, val_idx) in enumerate(folds, 1):
        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]
        rows.append({
            "fold": number,
            "train_runs": len(fold_train),
            "validation_runs": len(fold_val),
            "train_fails": int(fold_train["y"].sum()),
            "validation_fails": int(fold_val["y"].sum()),
            "train_start": fold_train["timestamp"].min(),
            "train_end": fold_train["timestamp"].max(),
            "validation_start": fold_val["timestamp"].min(),
            "validation_end": fold_val["timestamp"].max(),
            "train_before_validation": fold_train["timestamp"].max() < fold_val["timestamp"].min(),
            "shared_run_ids": len(set(fold_train["run_id"]) & set(fold_val["run_id"])),
        })
    return pd.DataFrame(rows)


def candidate_thresholds(scores) -> np.ndarray:
    # A run is flagged as a fail when score >= threshold. Using each distinct score
    # keeps tied runs on the same side; +inf is the "never raise an alarm" threshold.
    return np.append(np.unique(np.asarray(scores, dtype=float)), np.inf)


def _sorted_scores_by_class(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fails = np.sort(scores[y_true == 1])
    passes = np.sort(scores[y_true == 0])
    if fails.size == 0 or passes.size == 0:
        raise ValueError("Both pass and fail runs are required")
    return fails, passes


def threshold_at_fpr(y_true, scores, max_fpr: float = 0.05) -> float:
    fails, passes = _sorted_scores_by_class(y_true, scores)
    thresholds = candidate_thresholds(scores)
    false_positives = passes.size - np.searchsorted(passes, thresholds, side="left")
    within_budget = false_positives / passes.size <= max_fpr
    # The lowest threshold inside the false alarm budget catches the most fails.
    return float(thresholds[np.argmax(within_budget)])


def minimum_ber_threshold(y_true, scores) -> float:
    fails, passes = _sorted_scores_by_class(y_true, scores)
    thresholds = candidate_thresholds(scores)
    false_positive_rate = (passes.size - np.searchsorted(passes, thresholds, side="left")) / passes.size
    false_negative_rate = np.searchsorted(fails, thresholds, side="left") / fails.size
    balanced_error = 0.5 * (false_positive_rate + false_negative_rate)
    best = np.flatnonzero(np.isclose(balanced_error, balanced_error.min()))
    # On ties, prefer the highest threshold: same BER with fewer false alarms.
    return float(thresholds[best[-1]])


def predict_at_threshold(scores, threshold: float) -> np.ndarray:
    return (np.asarray(scores, dtype=float) >= threshold).astype(int)


def evaluate_scores(y_true, scores, threshold: float) -> dict:
    metrics = binary_metrics(y_true, predict_at_threshold(scores, threshold))
    return {
        "threshold": threshold,
        **metrics,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": _rate(metrics["tp"], metrics["tp"] + metrics["fp"]),
        "failures_detected": metrics["tp"],
        "failures_missed": metrics["fn"],
    }


def clopper_pearson(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Need 0 <= successes <= trials and trials > 0")
    tail = (1 - confidence) / 2
    lower = beta.ppf(tail, successes, trials - successes + 1) if successes > 0 else 0.0
    upper = beta.ppf(1 - tail, successes + 1, trials - successes) if successes < trials else 1.0
    return float(lower), float(upper)


def stratified_bootstrap(
    y_true,
    scores,
    threshold: float,
    n_resamples: int = 2000,
    seed: int = SEED,
) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fail_idx = np.flatnonzero(y_true == 1)
    pass_idx = np.flatnonzero(y_true == 0)
    rng = np.random.default_rng(seed)

    rows = []
    for _ in range(n_resamples):
        # Resampling each class separately keeps 26 fails in every replicate,
        # so AUC and BER are always defined. The threshold stays frozen.
        idx = np.concatenate([
            rng.choice(fail_idx, fail_idx.size),
            rng.choice(pass_idx, pass_idx.size),
        ])
        metrics = evaluate_scores(y_true[idx], scores[idx], threshold)
        rows.append({
            "roc_auc": metrics["roc_auc"],
            "balanced_error_rate": metrics["balanced_error_rate"],
            "fail_recall": metrics["fail_recall"],
        })
    return pd.DataFrame(rows)


def percentile_interval(values, confidence: float = 0.95) -> tuple[float, float]:
    tail = 100 * (1 - confidence) / 2
    lower, upper = np.percentile(np.asarray(values, dtype=float), [tail, 100 - tail])
    return float(lower), float(upper)
