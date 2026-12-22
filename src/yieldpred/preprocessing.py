import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class FeatureFilter(TransformerMixin, BaseEstimator):
    """Keep sensors with more than one distinct observed value in the fitted data."""

    def fit(self, X: pd.DataFrame, y=None):
        # Fitted on training rows only: a sensor that varies only in later runs
        # must not be selected using information from those runs.
        distinct_values = X.nunique(dropna=True)
        self.columns_ = distinct_values[distinct_values > 1].index.tolist()

        if not self.columns_:
            raise ValueError("No usable features found")

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_")
        return X.loc[:, self.columns_].copy()


def build_preprocessor() -> Pipeline:
    # One pipeline, so every statistic is learned inside the training fold.
    return Pipeline([
        ("filter", FeatureFilter()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
