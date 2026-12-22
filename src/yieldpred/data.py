from pathlib import Path

import pandas as pd

from yieldpred import RAW_DIR

N_FEATURES = 590

TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"

LABEL_TO_TARGET = {-1: 0, 1: 1}

META_COLUMNS = ["run_id", "timestamp", "y"]


def read_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)

    if df.shape[1] != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} columns, got {df.shape[1]}")

    non_numeric = df.columns[~df.dtypes.map(pd.api.types.is_numeric_dtype)]
    if len(non_numeric) > 0:
        raise ValueError(f"Non-numeric values in columns {list(non_numeric)}")

    df.columns = [f"f{i:03d}" for i in range(N_FEATURES)]
    return df


def read_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=" ",
        header=None,
        names=["label", "timestamp_raw"],
        quotechar='"',
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp_raw"],
        format=TIMESTAMP_FORMAT,
        errors="raise",
    )

    if df["timestamp"].isna().any():
        raise ValueError("Missing timestamp in labels file")

    if not df["label"].isin([-1, 1]).all():
        raise ValueError("Labels must be -1 (pass) or 1 (fail)")

    return df


def join_by_position(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    # The files share no key, so row i of each file is taken to be the same run.
    if len(features) != len(labels):
        raise ValueError(
            f"Row count mismatch: {len(features)} feature rows, "
            f"{len(labels)} label rows"
        )

    meta = pd.DataFrame(
        {
            "run_id": range(len(labels)),
            "timestamp": labels["timestamp"].to_numpy(),
            "y": labels["label"].map(LABEL_TO_TARGET).astype(int).to_numpy(),
        }
    )
    return pd.concat([meta, features.reset_index(drop=True)], axis=1)


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["timestamp", "run_id"]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in META_COLUMNS]


def load_secom(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    features = read_features(raw_dir / "secom.data")
    labels = read_labels(raw_dir / "secom_labels.data")
    return sort_chronologically(join_by_position(features, labels))


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[feature_columns(df)].copy()
    y = df["y"].copy()
    return X, y
