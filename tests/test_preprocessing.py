import numpy as np
import pandas as pd
import pytest

from yieldpred.preprocessing import FeatureFilter, build_preprocessor


def make_train_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame({
        "useful": [1.0, 2.0, np.nan, 4.0, 10.0],
        "constant": [5.0, 5.0, np.nan, 5.0, 5.0],
        "empty": [np.nan] * 5,
        "other": [0.0, 1.0, 0.0, 1.0, 0.0],
    })
    test = pd.DataFrame({
        "useful": [np.nan, 1000.0],
        "constant": [7.0, 9.0],
        "empty": [3.0, 4.0],
        "other": [np.nan, 1.0],
    })
    return train, test


def test_filter_removes_constant_and_empty_columns():
    train, _ = make_train_test()
    kept = FeatureFilter().fit(train).columns_
    assert kept == ["useful", "other"]


def test_filter_rejects_data_without_usable_features():
    with pytest.raises(ValueError, match="No usable features"):
        FeatureFilter().fit(pd.DataFrame({"a": [1.0, 1.0], "b": [np.nan, np.nan]}))


def test_test_columns_that_vary_only_in_test_are_still_dropped():
    train, test = make_train_test()
    out = FeatureFilter().fit(train).transform(test)
    assert list(out.columns) == ["useful", "other"]


def test_imputation_and_scaling_use_training_statistics_only():
    train, test = make_train_test()
    preprocessor = build_preprocessor().fit(train)
    imputer = preprocessor.named_steps["imputer"]
    scaler = preprocessor.named_steps["scaler"]

    expected_medians = train[["useful", "other"]].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, expected_medians)

    imputed_train = train[["useful", "other"]].fillna(train[["useful", "other"]].median())
    np.testing.assert_allclose(scaler.mean_, imputed_train.mean().to_numpy())

    transformed_train = preprocessor.transform(train)
    np.testing.assert_allclose(transformed_train.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(transformed_train.std(axis=0), 1)


def test_unseen_test_values_do_not_change_the_fitted_preprocessor():
    train, test = make_train_test()
    preprocessor = build_preprocessor().fit(train)
    before = preprocessor.transform(train)

    transformed_test = preprocessor.transform(test)

    np.testing.assert_allclose(preprocessor.transform(train), before)
    assert not np.isnan(transformed_test).any()
    useful_median_scaled = before[2, 0]
    assert transformed_test[0, 0] == pytest.approx(useful_median_scaled)
    assert transformed_test[1, 0] > before[:, 0].max()
