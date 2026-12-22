import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC

from yieldpred import SEED
from yieldpred.preprocessing import FeatureFilter, build_preprocessor


def build_logistic_model(
    alpha: float = 1.0,
    l1_ratio: float = 0.0,
    class_weight: str | None = "balanced",
) -> Pipeline:
    model = LogisticRegression(
        alpha=alpha,
        l1_ratio=l1_ratio,
        solver="auto",
        class_weight=class_weight,
        max_iter=5000,
        random_state=SEED,
    )

    return Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", model),
    ])


def build_random_forest(
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_features: str | float = "sqrt",
    class_weight: str | None = "balanced",
    n_estimators: int = 500,
) -> Pipeline:
    # Trees split on value order, so scaling would not change the model.
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=SEED,
    )
    return Pipeline([
        ("filter", FeatureFilter()),
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", model),
    ])


def build_hist_gradient_boosting(
    learning_rate: float = 0.1,
    max_iter: int = 100,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.0,
    class_weight: str | None = "balanced",
) -> Pipeline:
    # Missing values are handled natively, so no imputer is needed.
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        class_weight=class_weight,
        early_stopping=False,
        random_state=SEED,
    )
    return Pipeline([
        ("filter", FeatureFilter()),
        ("classifier", model),
    ])


def build_rbf_svm(
    C: float = 1.0,
    gamma: str | float = "scale",
    k_features: int | str = "all",
    class_weight: str | None = "balanced",
    clip_value: float | None = None,
) -> Pipeline:
    model = SVC(kernel="rbf", C=C, gamma=gamma, class_weight=class_weight)
    steps = [("preprocessing", build_preprocessor())]
    if clip_value is not None:
        # Caps extreme standardised values so single sensors cannot dominate RBF distances.
        bounds = {"a_min": -clip_value, "a_max": clip_value}
        steps.append(("clip", FunctionTransformer(np.clip, kw_args=bounds)))
    # SelectKBest sits in the pipeline, so features are chosen from training folds only.
    steps += [
        ("selector", SelectKBest(f_classif, k=k_features)),
        ("classifier", model),
    ]
    return Pipeline(steps)


MODEL_BUILDERS = {
    "logistic_regression": build_logistic_model,
    "random_forest": build_random_forest,
    "hist_gradient_boosting": build_hist_gradient_boosting,
    "rbf_svm": build_rbf_svm,
}


def build_model(family: str, **parameters) -> Pipeline:
    if family not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model family: {family}")
    return MODEL_BUILDERS[family](**parameters)


def model_scores(model: Pipeline, X) -> np.ndarray:
    # SVC gives probabilities only with probability=True, which adds an internal
    # cross-validation; its decision values already rank the runs.
    if isinstance(model[-1], SVC):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def default_threshold(family: str) -> float:
    # 0 is the SVM decision boundary; 0.5 is the midpoint of a probability.
    return 0.0 if family == "rbf_svm" else 0.5

