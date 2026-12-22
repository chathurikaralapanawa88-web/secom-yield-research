from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from yieldpred import SEED
from yieldpred.preprocessing import build_preprocessor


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