from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from yieldpred.data import split_features_target
from yieldpred.evaluation import chronological_folds
from yieldpred.models import build_logistic_model


def tune_logistic_regression(train: pd.DataFrame) -> pd.DataFrame:
    X, y = split_features_target(train)
    folds = chronological_folds(train)

    alphas = [0.1, 1.0, 10.0, 31.6, 100.0]
    penalties = [0.0, 1.0]
    weights = [None, "balanced"]

    results = []

    for alpha, l1_ratio, weight in product(alphas, penalties, weights):
        scores = []
        constant_folds = 0

        for train_idx, val_idx in folds:
            model = build_logistic_model(
                alpha=alpha,
                l1_ratio=l1_ratio,
                class_weight=weight,
            )

            model.fit(X.iloc[train_idx], y.iloc[train_idx])

            probabilities = model.predict_proba(X.iloc[val_idx])[:, 1]

            if np.unique(probabilities).size == 1:
                constant_folds += 1

            auc = roc_auc_score(y.iloc[val_idx], probabilities)
            scores.append(auc)

        results.append({
            "alpha": alpha,
            "penalty": "L1" if l1_ratio == 1.0 else "L2",
            "l1_ratio": l1_ratio,
            "class_weight": weight or "unweighted",
            "mean_auc": np.mean(scores),
            "std_auc": np.std(scores, ddof=1),
            "constant_folds": constant_folds,
            "eligible": constant_folds == 0,
            **{f"fold_{i}": score for i, score in enumerate(scores, 1)},
        })

    return pd.DataFrame(results).sort_values(
        ["eligible", "mean_auc", "alpha"],
        ascending=False,
    ).reset_index(drop=True)


def selected_configuration(results: pd.DataFrame) -> pd.Series:
    eligible = results[results["eligible"]]
    if eligible.empty:
        raise ValueError("Every configuration produced constant validation scores")
    return eligible.sort_values(["mean_auc", "alpha"], ascending=False).iloc[0]


def model_parameters(configuration: pd.Series) -> dict:
    weight = configuration["class_weight"]
    return {
        "alpha": float(configuration["alpha"]),
        "l1_ratio": float(configuration["l1_ratio"]),
        "class_weight": None if weight == "unweighted" else weight,
    }


def out_of_fold_scores(
    train: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    parameters: dict,
) -> pd.DataFrame:
    X, y = split_features_target(train)
    frames = []

    for fold, (train_idx, val_idx) in enumerate(folds, 1):
        model = build_logistic_model(**parameters)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        frames.append(pd.DataFrame({
            "run_id": train["run_id"].iloc[val_idx].to_numpy(),
            "timestamp": train["timestamp"].iloc[val_idx].to_numpy(),
            "fold": fold,
            "y": y.iloc[val_idx].to_numpy(),
            "score": model.predict_proba(X.iloc[val_idx])[:, 1],
        }))

    return pd.concat(frames, ignore_index=True)
