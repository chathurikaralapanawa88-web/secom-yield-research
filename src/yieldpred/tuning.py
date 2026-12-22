import warnings
from itertools import product

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from yieldpred.data import split_features_target
from yieldpred.evaluation import chronological_folds
from yieldpred.models import build_model, model_scores

TASK2_SEARCH_SPACE = {
    "alpha": [0.1, 1.0, 10.0, 31.6, 100.0],
    "l1_ratio": [0.0, 1.0],
    "class_weight": [None, "balanced"],
}

TASK2_LOGISTIC_PARAMETERS = {"alpha": 0.1, "l1_ratio": 0.0, "class_weight": "balanced"}

# Fixed before any Task 3 model was fitted.
TASK3_SEARCH_SPACES = {
    "random_forest": {
        "max_depth": [8, None],
        "min_samples_leaf": [5, 1],
        "max_features": ["sqrt", 0.2],
        "class_weight": [None, "balanced"],
    },
    "hist_gradient_boosting": {
        "learning_rate": [0.05, 0.1],
        "max_iter": [100, 300],
        "max_leaf_nodes": [7, 31],
        "min_samples_leaf": [20],
        "l2_regularization": [1.0, 0.0],
        "class_weight": [None, "balanced"],
    },
    "rbf_svm": {
        "k_features": [40, "all"],
        "C": [0.1, 1.0, 10.0],
        "gamma": [0.001, "scale"],
        "class_weight": [None, "balanced"],
    },
}

# Follow-up added after the first SVM grid scored near or below chance in
# training cross-validation: clip standardised values and try a smaller
# feature subset. Selected on training folds only.
TASK3_SVM_FOLLOW_UP_SPACE = {
    "k_features": [10, 40],
    "C": [0.1, 1.0, 10.0],
    "gamma": [0.001, "scale"],
    "class_weight": [None, "balanced"],
    "clip_value": [5.0],
}

FoldList = list[tuple[np.ndarray, np.ndarray]]


def parameter_grid(search_space: dict[str, list]) -> list[dict]:
    names = list(search_space)
    return [dict(zip(names, values)) for values in product(*search_space.values())]


def evaluate_configuration(
    train: pd.DataFrame,
    folds: FoldList,
    family: str,
    parameters: dict,
) -> dict:
    X, y = split_features_target(train)
    scores = []
    constant_folds = 0
    convergence_warnings = 0

    for train_idx, val_idx in folds:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = build_model(family, **parameters)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
        convergence_warnings += sum(issubclass(w.category, ConvergenceWarning) for w in caught)

        # A fold where every run gets the same score has AUC 0.5 by definition,
        # so it says nothing about ranking; such configurations are excluded.
        validation_scores = model_scores(model, X.iloc[val_idx])
        if np.unique(validation_scores).size == 1:
            constant_folds += 1
        scores.append(roc_auc_score(y.iloc[val_idx], validation_scores))

    return {
        "family": family,
        "parameters": parameters,
        "mean_auc": float(np.mean(scores)),
        "std_auc": float(np.std(scores, ddof=1)),
        "constant_folds": constant_folds,
        "eligible": constant_folds == 0,
        "convergence_warnings": convergence_warnings,
        **{f"fold_{i}": float(score) for i, score in enumerate(scores, 1)},
    }


def tune_logistic_regression(train: pd.DataFrame) -> pd.DataFrame:
    folds = chronological_folds(train)
    fold_columns = [f"fold_{i}" for i in range(1, len(folds) + 1)]

    results = []
    for parameters in parameter_grid(TASK2_SEARCH_SPACE):
        result = evaluate_configuration(train, folds, "logistic_regression", parameters)
        results.append({
            "alpha": parameters["alpha"],
            "penalty": "L1" if parameters["l1_ratio"] == 1.0 else "L2",
            "l1_ratio": parameters["l1_ratio"],
            "class_weight": parameters["class_weight"] or "unweighted",
            "mean_auc": result["mean_auc"],
            "std_auc": result["std_auc"],
            "constant_folds": result["constant_folds"],
            "eligible": result["eligible"],
            **{column: result[column] for column in fold_columns},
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
    folds: FoldList,
    parameters: dict,
    family: str = "logistic_regression",
) -> pd.DataFrame:
    X, y = split_features_target(train)
    frames = []

    for fold, (train_idx, val_idx) in enumerate(folds, 1):
        model = build_model(family, **parameters)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        frames.append(pd.DataFrame({
            "run_id": train["run_id"].iloc[val_idx].to_numpy(),
            "timestamp": train["timestamp"].iloc[val_idx].to_numpy(),
            "fold": fold,
            "y": y.iloc[val_idx].to_numpy(),
            "score": model_scores(model, X.iloc[val_idx]),
        }))

    return pd.concat(frames, ignore_index=True)


def tune_model(
    train: pd.DataFrame,
    folds: FoldList,
    family: str,
    search_space: dict[str, list],
) -> pd.DataFrame:
    rows = [
        {"config_id": index, **evaluate_configuration(train, folds, family, parameters)}
        for index, parameters in enumerate(parameter_grid(search_space))
    ]
    return pd.DataFrame(rows)


def select_within_family(results: pd.DataFrame) -> pd.Series:
    eligible = results[results["eligible"]]
    if eligible.empty:
        raise ValueError("Every configuration produced constant validation scores")
    # Ties: lower fold spread first, then the earlier (simpler) grid entry.
    # Rounding stops floating-point noise from deciding a tie.
    ranked = eligible.assign(
        mean_rounded=eligible["mean_auc"].round(12),
        std_rounded=eligible["std_auc"].round(12),
    ).sort_values(
        ["mean_rounded", "std_rounded", "config_id"],
        ascending=[False, True, True],
    )
    return eligible.loc[ranked.index[0]]
