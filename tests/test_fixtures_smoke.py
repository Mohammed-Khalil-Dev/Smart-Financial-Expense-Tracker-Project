import json
import pandas as pd
import pytest


def test_sample_config_and_seed(sample_config, config_file):
    assert sample_config["project_id"] == "SFET-TP-01"
    assert sample_config["seed"] == 42
    assert config_file.exists()

    loaded = json.loads(config_file.read_text(encoding="utf-8"))
    assert loaded["seed"] == 42
    assert "amount" in loaded["required_columns"]


def test_valid_csv_fixture(valid_csv_path, valid_df):
    assert valid_csv_path.exists()
    df = pd.read_csv(valid_csv_path)
    assert len(df) == len(valid_df) == 3
    assert list(df.columns) == ["date", "category", "amount"]


def test_empty_csv_fixture(empty_csv_path):
    assert empty_csv_path.exists()
    with pytest.raises(pd.errors.EmptyDataError):
        pd.read_csv(empty_csv_path)


def test_corrupt_csv_fixture(corrupt_csv_path):
    assert corrupt_csv_path.exists()
    with pytest.raises((pd.errors.ParserError, UnicodeDecodeError)):
        pd.read_csv(corrupt_csv_path)


def test_missing_columns_csv_fixture(missing_col_csv_path, sample_config):
    df = pd.read_csv(missing_col_csv_path)
    missing = set(sample_config["required_columns"]) - set(df.columns)
    assert "category" in missing


def test_large_100k_csv_fixture(large_100k_csv_path):
    assert large_100k_csv_path.exists()
    df = pd.read_csv(large_100k_csv_path)
    assert len(df) == 100_000
    assert list(df.columns) == ["date", "category", "amount"]
