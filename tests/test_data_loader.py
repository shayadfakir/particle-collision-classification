"""Unit tests for CERN ATLAS dataset loading and schema validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    DERIVED_FEATURES,
    EXPECTED_COLUMNS,
    PHYSICS_FEATURES,
    PRIMITIVE_FEATURES,
    encode_binary_target,
    load_raw_dataset,
)


def test_schema_constants_match_official_spec() -> None:
    assert len(DERIVED_FEATURES) == 13
    assert len(PRIMITIVE_FEATURES) == 17
    assert len(PHYSICS_FEATURES) == 30
    assert len(EXPECTED_COLUMNS) == 35
    assert len(set(EXPECTED_COLUMNS)) == 35


def test_encode_binary_target_valid_and_invalid() -> None:
    encoded = encode_binary_target(pd.Series(["s", "b", "s"]))
    assert encoded.tolist() == [1, 0, 1]

    with pytest.raises(ValueError, match="Unexpected label values"):
        encode_binary_target(pd.Series(["s", "unknown"]))


def test_load_raw_dataset_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(raw_path=tmp_path / "does_not_exist.csv.gz")


def test_load_raw_dataset_malformed_columns_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv.gz"
    pd.DataFrame({"EventId": [1, 2], "Label": ["s", "b"]}).to_csv(
        bad_csv, index=False, compression="gzip"
    )
    with pytest.raises(ValueError, match="missing expected official columns"):
        load_raw_dataset(raw_path=bad_csv)


def test_load_raw_dataset_valid_mini_csv(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    data = {col: rng.normal(size=5) for col in EXPECTED_COLUMNS}
    data["EventId"] = [101, 102, 103, 104, 105]
    data["Label"] = ["s", "b", "s", "b", "s"]
    data["KaggleSet"] = ["t"] * 5
    mini_csv = tmp_path / "mini.csv.gz"
    pd.DataFrame(data).to_csv(mini_csv, index=False, compression="gzip")

    loaded = load_raw_dataset(raw_path=mini_csv, nrows=3)
    assert loaded.shape == (3, 35)
    assert list(loaded.columns) == list(EXPECTED_COLUMNS)
