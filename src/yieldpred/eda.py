import pandas as pd

from yieldpred.data import feature_columns


def missing_per_column(df: pd.DataFrame) -> pd.DataFrame:
    features = df[feature_columns(df)]
    n_missing = features.isna().sum()
    table = pd.DataFrame(
        {
            "column": n_missing.index,
            "n_missing": n_missing.to_numpy(),
            "pct_missing": 100 * n_missing.to_numpy() / len(features),
        }
    )
    return table.sort_values("n_missing", ascending=False, kind="stable").reset_index(
        drop=True
    )


def constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    features = df[feature_columns(df)]
    n_distinct = features.nunique(dropna=True)
    constant = n_distinct[n_distinct <= 1].index

    rows = []
    for column in constant:
        observed = features[column].dropna()
        value = observed.iloc[0] if len(observed) > 0 else float("nan")
        rows.append(
            {
                "column": column,
                "value": value,
                "n_observed": len(observed),
                "n_missing": len(features) - len(observed),
                "all_missing": len(observed) == 0,
                "is_zero": len(observed) > 0 and value == 0,
            }
        )
    columns = ["column", "value", "n_observed", "n_missing", "all_missing", "is_zero"]
    return pd.DataFrame(rows, columns=columns)


def duplicate_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    shared = df["timestamp"].duplicated(keep=False)
    return df.loc[shared, ["run_id", "timestamp", "y"]].sort_values(
        ["timestamp", "run_id"]
    )


def failure_rate_over_time(df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    grouped = df.set_index("timestamp")["y"].resample(freq)
    table = pd.DataFrame({"n_runs": grouped.count(), "n_fail": grouped.sum()})
    table["fail_rate"] = table["n_fail"] / table["n_runs"]
    return table


def dataset_summary(df: pd.DataFrame) -> dict:
    features = df[feature_columns(df)]
    missing = missing_per_column(df)
    constant = constant_columns(df)
    n_runs = len(df)
    n_fail = int(df["y"].sum())
    n_cells = features.size
    n_missing = int(missing["n_missing"].sum())
    start, end = df["timestamp"].min(), df["timestamp"].max()
    duplicates = duplicate_timestamps(df)

    return {
        "n_runs": n_runs,
        "n_features": features.shape[1],
        "n_pass": n_runs - n_fail,
        "n_fail": n_fail,
        "pct_pass": 100 * (n_runs - n_fail) / n_runs,
        "pct_fail": 100 * n_fail / n_runs,
        "pass_to_fail_ratio": (n_runs - n_fail) / n_fail,
        "first_timestamp": start.isoformat(),
        "last_timestamp": end.isoformat(),
        "duration_days": (end - start).total_seconds() / 86400,
        "n_missing_values": n_missing,
        "pct_missing_values": 100 * n_missing / n_cells,
        "n_columns_with_missing": int((missing["n_missing"] > 0).sum()),
        "n_columns_over_50pct_missing": int((missing["pct_missing"] > 50).sum()),
        "n_columns_all_missing": int(constant["all_missing"].sum()),
        "n_constant_columns": int((~constant["all_missing"]).sum()),
        "n_constant_zero_columns": int(constant["is_zero"].sum()),
        "n_shared_timestamps": int(duplicates["timestamp"].nunique()),
        "n_runs_with_shared_timestamp": len(duplicates),
    }
