import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from yieldpred import SEED
from yieldpred.data import META_COLUMNS, split_features_target
from yieldpred.evaluation import (
    _stratified_resamples,
    evaluate_scores,
    minimum_ber_threshold,
    threshold_at_fpr,
)
from yieldpred.models import build_logistic_model, model_scores
from yieldpred.preprocessing import FeatureFilter

# Fixed before any Task 4 result (the brief's 40-feature baseline).
K_FEATURES = 40


def random_split(
    df: pd.DataFrame,
    seed: int,
    train_fraction: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        df, train_size=train_fraction, stratify=df["y"], random_state=seed
    )
    return train.sort_index(), test.sort_index()


def random_folds(
    train: pd.DataFrame,
    seed: int,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(train, train["y"]))


def preprocess_before_split(
    df: pd.DataFrame,
    filter_features: bool = False,
    k_features: int | None = None,
) -> pd.DataFrame:
    # INTENTIONAL LEAKAGE (Task 4 only): fitted on all runs, including test labels.
    X, y = split_features_target(df)
    if filter_features:
        X = FeatureFilter().fit(X).transform(X)
    X = X.fillna(X.median())
    if k_features is not None:
        selector = SelectKBest(f_classif, k=k_features).fit(X, y)
        X = X.loc[:, selector.get_support()]
    return pd.concat([df[META_COLUMNS], X], axis=1)


def scaled_logistic_model(parameters: dict) -> Pipeline:
    classifier = build_logistic_model(**parameters).named_steps["classifier"]
    return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])


def train_only_selection_model(parameters: dict, k_features: int = K_FEATURES) -> Pipeline:
    classifier = build_logistic_model(**parameters).named_steps["classifier"]
    return Pipeline([
        ("filter", FeatureFilter()),
        ("imputer", SimpleImputer(strategy="median")),
        ("selector", SelectKBest(f_classif, k=k_features)),
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])


def evaluate_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    model: Pipeline,
    seed: int,
    max_fpr: float = 0.05,
) -> tuple[dict, np.ndarray]:
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)
    model = clone(model).set_params(classifier__random_state=seed)

    val_y, val_scores = [], []
    for train_idx, val_idx in folds:
        fold_model = clone(model).fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        val_y.append(y_train.iloc[val_idx].to_numpy())
        val_scores.append(model_scores(fold_model, X_train.iloc[val_idx]))
    val_y, val_scores = np.concatenate(val_y), np.concatenate(val_scores)
    threshold = minimum_ber_threshold(val_y, val_scores)
    fpr_threshold = threshold_at_fpr(val_y, val_scores, max_fpr)
    validation = evaluate_scores(val_y, val_scores, threshold)

    test_scores = model_scores(clone(model).fit(X_train, y_train), X_test)
    metrics = evaluate_scores(y_test, test_scores, threshold)
    at_fpr = evaluate_scores(y_test, test_scores, fpr_threshold)
    retrospective = evaluate_scores(
        y_test, test_scores, threshold_at_fpr(y_test, test_scores, max_fpr)
    )
    result = {
        "train_runs": len(train),
        "test_runs": len(test),
        "train_fails": int(y_train.sum()),
        "test_fails": int(y_test.sum()),
        "threshold": threshold,
        "validation_auc": validation["roc_auc"],
        "validation_ber": validation["balanced_error_rate"],
        "roc_auc": metrics["roc_auc"],
        "balanced_error_rate": metrics["balanced_error_rate"],
        "fail_recall": metrics["fail_recall"],
        "false_positive_rate": metrics["false_positive_rate"],
        "failures_detected": metrics["failures_detected"],
        "failures_missed": metrics["failures_missed"],
        "val_fpr5_failures_detected": at_fpr["failures_detected"],
        "val_fpr5_false_positive_rate": at_fpr["false_positive_rate"],
        "retrospective_recall_fpr5": retrospective["fail_recall"],
    }
    return result, test_scores


def summarise_seeds(results: pd.DataFrame, reference: str) -> pd.DataFrame:
    summary = results.groupby("condition", sort=False).agg(
        seeds=("seed", "size"),
        mean_auc=("roc_auc", "mean"),
        sd_auc=("roc_auc", "std"),
        min_auc=("roc_auc", "min"),
        max_auc=("roc_auc", "max"),
        mean_ber=("balanced_error_rate", "mean"),
        sd_ber=("balanced_error_rate", "std"),
        min_ber=("balanced_error_rate", "min"),
        max_ber=("balanced_error_rate", "max"),
        mean_recall=("fail_recall", "mean"),
        mean_fpr=("false_positive_rate", "mean"),
        mean_retrospective_recall_fpr5=("retrospective_recall_fpr5", "mean"),
    )
    summary["auc_change"] = summary["mean_auc"] - summary.loc[reference, "mean_auc"]
    summary["ber_improvement"] = summary.loc[reference, "mean_ber"] - summary["mean_ber"]
    return summary.reset_index()


def sensor_importance(model: Pipeline, sensors: list[str]) -> pd.Series:
    kept = model.named_steps["preprocessing"].named_steps["filter"].columns_
    importance = pd.Series(0.0, index=sensors)
    importance[kept] = np.abs(model.named_steps["classifier"].coef_[0])
    return importance


def top_sensors(importance: pd.Series, n_top: int = 10) -> list[str]:
    ranked = sorted(importance.items(), key=lambda item: (-item[1], item[0]))
    return [sensor for sensor, _ in ranked[:n_top]]


def bootstrap_top_sensors(
    train: pd.DataFrame,
    parameters: dict,
    n_samples: int = 20,
    n_top: int = 10,
    seed: int = SEED,
) -> pd.DataFrame:
    X, y = split_features_target(train)
    rows = []
    for sample, idx in enumerate(_stratified_resamples(y.to_numpy(), n_samples, seed), 1):
        model = build_logistic_model(**parameters).fit(X.iloc[idx], y.iloc[idx])
        importance = sensor_importance(model, list(X.columns))
        for rank, sensor in enumerate(top_sensors(importance, n_top), 1):
            rows.append({"sample": sample, "rank": rank, "sensor": sensor,
                         "abs_coefficient": importance[sensor]})
    return pd.DataFrame(rows)


def selection_frequency(top_table: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    counts = top_table["sensor"].value_counts()
    table = pd.DataFrame({"sensor": counts.index, "count": counts.to_numpy()})
    table["frequency"] = table["count"] / n_samples
    table["percent"] = 100 * table["frequency"]
    return table.sort_values(["count", "sensor"], ascending=[False, True]).reset_index(drop=True)
