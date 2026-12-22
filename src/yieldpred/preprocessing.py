import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import StandardScaler

class FeatureFilter(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y=None):
        distinct_values = X.nunique(dropna=True)
        self.columns_ = distinct_values[distinct_values > 1].index.tolist()

        if not self.columns_:
            raise ValueError("No usable features found")

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_")
        return X.loc[:, self.columns_].copy()


def build_preprocessor() -> Pipeline:
    return Pipeline([
        ("filter", FeatureFilter()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])