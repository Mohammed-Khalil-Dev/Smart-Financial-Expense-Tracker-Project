import json
from pathlib import Path
import pandas as pd


def test_config_file_fixture(config_file: Path, sample_config: dict):
    loaded = json.loads(config_file.read_text(encoding="utf-8"))
    assert loaded["required_columns"] == sample_config["required_columns"]
    assert loaded["random_seed"] == 42


def test_valid_csv_fixture(valid_csv_path: Path, valid_df: pd.DataFrame):
    df = pd.read_csv(valid_csv_path)
    assert list(df.columns) == list(valid_df.columns)
    assert len(df) == len(valid_df)


def test_empty_csv_fixture(empty_csv_path: Path):
    assert empty_csv_path.exists()
    assert empty_csv_path.stat().st_size == 0


def test_corrupt_csv_fixture(corrupt_csv_path: Path):
    assert corrupt_csv_path.exists()
    raw_text = corrupt_csv_path.read_text(encoding="utf-8")
    assert "INVALID_AMOUNT" in raw_text


def test_missing_col_csv_fixture(missing_col_csv_path: Path):
    df = pd.read_csv(missing_col_csv_path)
    assert "amount" not in df.columns
    assert "category" not in df.columns


def test_large_100k_csv_fixture(large_100k_csv_path: Path):
    df = pd.read_csv(large_100k_csv_path)
    assert len(df) == 100_000
    assert {"transaction_id", "date", "category", "amount", "payment_method"}.issubset(
        df.columns
    )
