import numpy as np
import pandas as pd
import pytest

from yieldpred.eda import (
    constant_columns,
    dataset_summary,
    duplicate_timestamps,
    failure_rate_over_time,
    missing_per_column,
)


@pytest.fixture
def small_df():
    return pd.DataFrame(
        {
            "run_id": [0, 1, 2, 3],
            "timestamp": pd.to_datetime(
                ["2008-01-01", "2008-01-01", "2008-01-09", "2008-01-10"]
            ),
            "y": [0, 1, 0, 1],
            "varying": [1.0, 2.0, np.nan, 4.0],
            "zero_with_gaps": [0.0, np.nan, 0.0, np.nan],
            "constant_five": [5.0, 5.0, 5.0, 5.0],
            "empty": [np.nan] * 4,
        }
    )


def test_missing_per_column_counts_only_sensors(small_df):
    table = missing_per_column(small_df).set_index("column")

    assert "y" not in table.index
    assert table.loc["empty", "n_missing"] == 4
    assert table.loc["zero_with_gaps", "pct_missing"] == 50
    assert table.loc["varying", "n_missing"] == 1
    assert table.index[0] == "empty"


def test_constant_columns_ignore_missing_values(small_df):
    table = constant_columns(small_df).set_index("column")

    assert set(table.index) == {"zero_with_gaps", "constant_five", "empty"}
    assert table.loc["zero_with_gaps", "is_zero"]
    assert not table.loc["constant_five", "is_zero"]
    assert table.loc["empty", "all_missing"]


def test_duplicate_timestamps_lists_every_run_in_a_group(small_df):
    assert list(duplicate_timestamps(small_df)["run_id"]) == [0, 1]


def test_failure_rate_over_time_by_week(small_df):
    weekly = failure_rate_over_time(small_df, freq="W")

    assert list(weekly["n_runs"]) == [2, 2]
    assert list(weekly["fail_rate"]) == [0.5, 0.5]


def test_dataset_summary_separates_empty_and_constant_columns(small_df):
    summary = dataset_summary(small_df)

    assert summary["n_features"] == 4
    assert summary["n_missing_values"] == 7
    assert summary["pct_missing_values"] == pytest.approx(100 * 7 / 16)
    assert summary["n_columns_all_missing"] == 1
    assert summary["n_constant_columns"] == 2
    assert summary["n_constant_zero_columns"] == 1
    assert summary["n_columns_over_50pct_missing"] == 1
    assert summary["duration_days"] == 9
