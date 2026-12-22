import numpy as np
from sklearn.metrics import confusion_matrix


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
