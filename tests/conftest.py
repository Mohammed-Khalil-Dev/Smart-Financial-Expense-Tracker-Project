import os

os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def set_seed():
    import random
    import numpy as np

    random.seed(42)
    np.random.seed(42)


@pytest.fixture
def sample_config() -> dict:
    return {
        "project_id": "SFET-TP-01",
        "seed": 42,
        "required_columns": ["date", "category", "amount"],
        "save_to_outputs": False,
    }


@pytest.fixture
def config_file(tmp_path: Path, sample_config: dict) -> Path:
    import json

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(sample_config, indent=2), encoding="utf-8")
    return cfg_path


@pytest.fixture
def valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "category": ["Food", "Transport", "Bills"],
            "amount": [25.5, 12.0, 150.0],
        }
    )


@pytest.fixture
def valid_csv_path(tmp_path: Path, valid_df: pd.DataFrame) -> Path:
    path = tmp_path / "valid_expenses.csv"
    valid_df.to_csv(path, index=False)
    return path


@pytest.fixture
def empty_csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "empty_expenses.csv"
    path.write_text("", encoding="utf-8")
    return path


@pytest.fixture
def corrupt_csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "corrupt_expenses.csv"
    path.write_bytes(b"\xff\xfe\xfd\x00not_valid_csv_data\x80\x81")
    return path


@pytest.fixture
def missing_col_csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "missing_col_expenses.csv"
    df = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02"],
            "amount": [10.0, 20.0],
        }
    )
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def large_100k_csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "large_100k_expenses.csv"
    n_rows = 100_000
    df = pd.DataFrame(
        {
            "date": ["2026-12-01"] * n_rows,
            "category": ["Groceries"] * n_rows,
            "amount": [15.0] * n_rows,
        }
    )
    df.to_csv(path, index=False)
    return path
