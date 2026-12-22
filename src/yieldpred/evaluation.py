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


def _check_chronological(timestamps: pd.Series) -> None:
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be complete and chronological")


def chronological_split(
    df: pd.DataFrame,
    train_fraction: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")

    timestamps = df["timestamp"]
    _check_chronological(timestamps)

    split_index = int(len(df) * train_fraction)
    if split_index == 0:
        raise ValueError("Not enough rows for training")

    # Runs logged at the same time stay together, so no test run is
    # recorded at or before the last training run.
    while (
        split_index < len(df)
        and timestamps.iloc[split_index - 1] == timestamps.iloc[split_index]
    ):
        split_index += 1

    if split_index == len(df):
        raise ValueError("No test rows remain after adjusting the split")

    return df.iloc[:split_index].copy(), df.iloc[split_index:].copy()


def chronological_folds(
    train: pd.DataFrame,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    timestamps = train["timestamp"]
    _check_chronological(timestamps)

    folds = []
    for train_idx, val_idx in TimeSeriesSplit(n_splits=n_splits).split(train):
        # Drop training runs that share the validation start time, so the
        # model never trains on a run logged alongside a validation run.
        val_start = timestamps.iloc[val_idx[0]]
        train_idx = train_idx[timestamps.iloc[train_idx].to_numpy() < val_start]

        if train["y"].iloc[train_idx].nunique() < 2:
            raise ValueError("Training fold must contain both classes")
        if train["y"].iloc[val_idx].nunique() < 2:
            raise ValueError("Validation fold must contain both classes")

        folds.append((train_idx, val_idx))

    return folds


def fold_summary(
    train: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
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
            "train_before_validation": (
                fold_train["timestamp"].max() < fold_val["timestamp"].min()
            ),
            "shared_run_ids": len(set(fold_train["run_id"]) & set(fold_val["run_id"])),
        })
    return pd.DataFrame(rows)


def candidate_thresholds(scores) -> np.ndarray:
    # A run is flagged as a fail when score >= threshold. Using each distinct score
    # keeps tied runs on the same side; +inf is the "never raise an alarm" threshold.
    return np.append(np.unique(np.asarray(scores, dtype=float)), np.inf)


def _error_rates(y_true, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False positive and false negative rates at every candidate threshold."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fails = np.sort(scores[y_true == 1])
    passes = np.sort(scores[y_true == 0])
    if fails.size == 0 or passes.size == 0:
        raise ValueError("Both pass and fail runs are required")

    thresholds = candidate_thresholds(scores)
    # searchsorted(side="left") counts the runs scoring below each threshold.
    passes_below = np.searchsorted(passes, thresholds, side="left")
    fails_below = np.searchsorted(fails, thresholds, side="left")
    false_positive_rate = (passes.size - passes_below) / passes.size
    false_negative_rate = fails_below / fails.size
    return thresholds, false_positive_rate, false_negative_rate


def threshold_at_fpr(y_true, scores, max_fpr: float = 0.05) -> float:
    thresholds, false_positive_rate, _ = _error_rates(y_true, scores)
    # The lowest threshold inside the false alarm budget catches the most fails.
    return float(thresholds[np.argmax(false_positive_rate <= max_fpr)])


def minimum_ber_threshold(y_true, scores) -> float:
    thresholds, false_positive_rate, false_negative_rate = _error_rates(y_true, scores)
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


def clopper_pearson(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Need 0 <= successes <= trials and trials > 0")
    tail = (1 - confidence) / 2
    lower = beta.ppf(tail, successes, trials - successes + 1) if successes > 0 else 0.0
    upper = beta.ppf(1 - tail, successes + 1, trials - successes) if successes < trials else 1.0
    return float(lower), float(upper)


def _stratified_resamples(y_true: np.ndarray, n_resamples: int, seed: int):
    # Redrawing fails and passes separately keeps the number of fails fixed,
    # so AUC and BER are defined in every replicate.
    fail_idx = np.flatnonzero(y_true == 1)
    pass_idx = np.flatnonzero(y_true == 0)
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        yield np.concatenate([
            rng.choice(fail_idx, fail_idx.size),
            rng.choice(pass_idx, pass_idx.size),
        ])


def stratified_bootstrap(
    y_true,
    scores,
    threshold: float,
    n_resamples: int = 2000,
    seed: int = SEED,
) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    rows = []
    # The threshold stays frozen; only the test runs are resampled.
    for idx in _stratified_resamples(y_true, n_resamples, seed):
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


def paired_fold_difference(candidate_aucs, reference_aucs) -> dict:
    differences = (
        np.asarray(candidate_aucs, dtype=float) - np.asarray(reference_aucs, dtype=float)
    )
    if differences.size < 2:
        raise ValueError("At least two paired folds are required")
    return {
        "mean_difference": float(differences.mean()),
        "standard_error": float(differences.std(ddof=1) / np.sqrt(differences.size)),
        "n_folds": int(differences.size),
    }


def choose_model_by_cv(
    cv_summary: pd.DataFrame,
    reference: str = "logistic_regression",
    n_folds: int = 5,
) -> dict:
    fold_columns = [f"fold_{i}" for i in range(1, n_folds + 1)]
    ordered = cv_summary.assign(is_reference=cv_summary["family"] == reference)
    # Highest mean CV AUC leads; on an exact tie the reference model is kept.
    leader = ordered.sort_values(["mean_auc", "is_reference"], ascending=False).iloc[0]
    reference_row = ordered[ordered["is_reference"]].iloc[0]

    if leader["family"] == reference:
        return {
            "selected_family": reference,
            "leader_family": reference,
            "reason": "reference model has the highest mean validation AUC",
        }

    comparison = paired_fold_difference(leader[fold_columns], reference_row[fold_columns])
    # Simplicity safeguard (a heuristic, not a significance test): the leader must
    # beat the reference by more than one standard error of the paired fold differences.
    keeps_leader = comparison["mean_difference"] > comparison["standard_error"]
    if keeps_leader:
        reason = "leader improvement exceeds one standard error"
    else:
        reason = "leader improvement does not exceed one standard error; reference kept"
    return {
        "selected_family": leader["family"] if keeps_leader else reference,
        "leader_family": leader["family"],
        **comparison,
        "reason": reason,
    }


def paired_bootstrap_auc(
    y_true,
    scores_by_model: dict[str, np.ndarray],
    n_resamples: int = 2000,
    seed: int = SEED,
) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=int)
    scores = {name: np.asarray(values, dtype=float) for name, values in scores_by_model.items()}

    rows = []
    # Every model is scored on the same resampled runs, so differences are paired.
    for idx in _stratified_resamples(y_true, n_resamples, seed):
        rows.append({
            name: roc_auc_score(y_true[idx], values[idx]) for name, values in scores.items()
        })
    return pd.DataFrame(rows)
