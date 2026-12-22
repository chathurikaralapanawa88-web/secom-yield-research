import numpy as np
import pandas as pd
import pytest

from yieldpred import RAW_DIR
from yieldpred.data import (
    N_FEATURES,
    feature_columns,
    join_by_position,
    load_secom,
    read_features,
    read_labels,
    sort_chronologically,
)


def write_features(path, rows):
    path.write_text("\n".join(" ".join(row) for row in rows) + "\n")
    return path


def write_labels(path, lines):
    path.write_text("\n".join(lines) + "\n")
    return path


def feature_row(first_value="1.5", fill="0"):
    return [first_value] + [fill] * (N_FEATURES - 1)


@pytest.fixture
def raw_dir(tmp_path):
    write_features(
        tmp_path / "secom.data",
        [feature_row("10"), feature_row("NaN"), feature_row("30")],
    )
    write_labels(
        tmp_path / "secom_labels.data",
        [
            '-1 "02/01/2008 08:00:00"',
            '1 "01/01/2008 08:00:00"',
            '-1 "02/01/2008 08:00:00"',
        ],
    )
    return tmp_path


def test_read_features_names_columns_and_keeps_nan(tmp_path):
    path = write_features(tmp_path / "f.data", [feature_row("NaN"), feature_row()])
    features = read_features(path)

    assert features.shape == (2, N_FEATURES)
    assert features.columns[0] == "f000"
    assert features.columns[-1] == "f589"
    assert np.isnan(features.loc[0, "f000"])


def test_read_features_rejects_wrong_feature_count(tmp_path):
    path = write_features(tmp_path / "f.data", [["1.0"] * (N_FEATURES - 1)])
    with pytest.raises(ValueError, match="Expected 590 columns"):
        read_features(path)


def test_read_features_rejects_non_numeric_value(tmp_path):
    path = write_features(tmp_path / "f.data", [feature_row("abc")])
    with pytest.raises(ValueError, match="Non-numeric"):
        read_features(path)


def test_read_labels_parses_day_first_timestamps(tmp_path):
    path = write_labels(tmp_path / "l.data", ['1 "03/02/2008 13:05:09"'])
    labels = read_labels(path)

    assert labels.loc[0, "timestamp"] == pd.Timestamp("2008-02-03 13:05:09")
    assert labels.loc[0, "label"] == 1


@pytest.mark.parametrize("bad_label", ["0", "2", "-2"])
def test_read_labels_rejects_invalid_label(tmp_path, bad_label):
    path = write_labels(tmp_path / "l.data", [f'{bad_label} "01/01/2008 08:00:00"'])
    with pytest.raises(ValueError, match="Labels must be"):
        read_labels(path)


@pytest.mark.parametrize(
    "bad_timestamp", ['"31/02/2008 08:00:00"', '"2008-01-01 08:00:00"', '"yesterday"']
)
def test_read_labels_rejects_invalid_timestamp(tmp_path, bad_timestamp):
    path = write_labels(tmp_path / "l.data", [f"-1 {bad_timestamp}"])
    with pytest.raises(ValueError):
        read_labels(path)


def test_read_labels_rejects_missing_timestamp(tmp_path):
    path = write_labels(
        tmp_path / "l.data", ['-1 "01/01/2008 08:00:00"', '1 ""']
    )
    with pytest.raises(ValueError, match="Missing timestamp"):
        read_labels(path)


def test_join_rejects_row_count_mismatch(raw_dir):
    features = read_features(raw_dir / "secom.data")
    labels = read_labels(raw_dir / "secom_labels.data")
    with pytest.raises(ValueError, match="Row count mismatch"):
        join_by_position(features.iloc[:2], labels)


def test_join_aligns_by_position_and_converts_target(raw_dir):
    features = read_features(raw_dir / "secom.data")
    labels = read_labels(raw_dir / "secom_labels.data")
    joined = join_by_position(features, labels)

    assert list(joined["run_id"]) == [0, 1, 2]
    assert list(joined["y"]) == [0, 1, 0]
    assert joined.loc[2, "f000"] == 30
    assert joined.loc[1, "timestamp"] == pd.Timestamp("2008-01-01 08:00:00")


def test_join_ignores_label_index(raw_dir):
    features = read_features(raw_dir / "secom.data")
    labels = read_labels(raw_dir / "secom_labels.data")
    labels.index = [2, 0, 1]
    joined = join_by_position(features, labels)

    assert list(joined["y"]) == [0, 1, 0]


def test_sort_chronologically_keeps_file_order_for_ties(raw_dir):
    features = read_features(raw_dir / "secom.data")
    labels = read_labels(raw_dir / "secom_labels.data")
    shuffled = join_by_position(features, labels).iloc[[2, 0, 1]]
    ordered = sort_chronologically(shuffled)

    assert list(ordered["run_id"]) == [1, 0, 2]
    assert ordered["timestamp"].is_monotonic_increasing
    assert list(ordered.index) == [0, 1, 2]


def test_feature_columns_exclude_metadata_and_target(raw_dir):
    columns = feature_columns(load_secom(raw_dir))

    assert len(columns) == N_FEATURES
    assert {"run_id", "timestamp", "y"}.isdisjoint(columns)


def test_load_secom_keeps_missing_values(raw_dir):
    df = load_secom(raw_dir)

    assert list(df["run_id"]) == [1, 0, 2]
    assert df["f000"].isna().sum() == 1
    assert df.loc[df["run_id"] == 1, "f000"].isna().all()


@pytest.mark.skipif(
    not (RAW_DIR / "secom.data").exists(), reason="SECOM data not downloaded"
)
def test_real_dataset_loads_consistently():
    df = load_secom()

    assert len(feature_columns(df)) == N_FEATURES
    assert set(df["y"].unique()) == {0, 1}
    assert df["timestamp"].is_monotonic_increasing
    assert sorted(df["run_id"]) == list(range(len(df)))
