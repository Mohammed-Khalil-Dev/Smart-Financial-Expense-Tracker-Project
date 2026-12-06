from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

RANDOM_SEED = 42

CORE_COLUMNS = [
    "transaction_id",
    "date",
    "category",
    "description",
    "amount",
    "payment_method",
]


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Fix NumPy and Python random seeds across tests for deterministic behavior."""
    np.random.seed(RANDOM_SEED)
    return RANDOM_SEED


@pytest.fixture
def sample_config(tmp_path: Path) -> dict:
    """Provide a sample config dictionary matching the SDD schema and paths."""
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    outputs_dir = tmp_path / "outputs"
    logs_dir = tmp_path / "logs"

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    return {
        "required_columns": CORE_COLUMNS,
        "critical_columns": ["date", "category", "amount"],
        "missing_value_strategy": "drop",
        "outlier_iqr_multiplier": 1.5,
        "random_seed": RANDOM_SEED,
        "paths": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(processed_dir),
            "outputs_dir": str(outputs_dir),
            "logs_dir": str(logs_dir),
            "app_log": str(logs_dir / "app.log"),
        },
        "model": {
            "batch_size": 32,
            "val_split": 0.2,
            "epochs": 2,
        },
    }


@pytest.fixture
def config_file(tmp_path: Path, sample_config: dict) -> Path:
    """Write a temporary config.json file and return its path."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(sample_config, indent=2), encoding="utf-8")
    return cfg_path


@pytest.fixture
def valid_df() -> pd.DataFrame:
    """Return a deterministic, realistic sample expense DataFrame including edge cases."""
    return pd.DataFrame(
        {
            "transaction_id": [
                "TXN-001",
                "TXN-002",
                "TXN-003",
                "TXN-004",
                "TXN-005",
                "TXN-006",
                "TXN-007",
                "TXN-008",
            ],
            "date": [
                "2026-10-01",
                "2026-10-02",
                "2026-10-03",
                "2026-10-04",
                "2026-10-05",
                "2026-10-06",
                "2026-10-07",
                "2026-10-07",  # duplicate transaction row for deduplication tests
            ],
            "category": [
                "Food",
                "Transport",
                "Utilities",
                "Food",
                "Entertainment",
                "Health",
                "Shopping",
                "Food",
            ],
            "description": [
                "Lunch campus cafe",
                "Bus pass top-up",
                "Internet bill",
                "Grocery run",
                "Cinema ticket",
                "Pharmacy items",
                "Bookstore purchase",
                "Grocery run",
            ],
            "amount": [24.50, 15.00, 120.00, 85.75, 45.00, 62.40, 95.00, 85.75],
            "payment_method": [
                "Card",
                "Cash",
                "Bank Transfer",
                "Card",
                "Apple Pay",
                "Card",
                "Cash",
                "Card",
            ],
        }
    )


@pytest.fixture
def valid_csv_path(tmp_path: Path, valid_df: pd.DataFrame) -> Path:
    """Create a valid UTF-8 expense CSV file in a temporary directory."""
    csv_path = tmp_path / "valid_expenses.csv"
    valid_df.to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path


@pytest.fixture
def empty_csv_path(tmp_path: Path) -> Path:
    """Create a completely empty (0-byte) CSV file."""
    csv_path = tmp_path / "empty_expenses.csv"
    csv_path.write_text("", encoding="utf-8")
    return csv_path


@pytest.fixture
def corrupt_csv_path(tmp_path: Path) -> Path:
    """Create a malformed / corrupted CSV file with broken quotes and invalid rows."""
    csv_path = tmp_path / "corrupt_expenses.csv"
    malformed_content = (
        "transaction_id,date,category,description,amount,payment_method\n"
        'TXN-100,2026-10-10,Food,"unclosed quote description,40.0,Card\n'
        "TXN-101,not-a-date,Transport,Broken row,INVALID_AMOUNT,\n"
        "<<<CORRUPT_BINARY_OR_GARBAGE_LINE>>>\n"
    )
    csv_path.write_text(malformed_content, encoding="utf-8")
    return csv_path


@pytest.fixture
def missing_col_csv_path(tmp_path: Path) -> Path:
    """Create a CSV file missing mandatory schema columns ('amount' and 'category')."""
    csv_path = tmp_path / "missing_cols_expenses.csv"
    df = pd.DataFrame(
        {
            "transaction_id": ["TXN-201", "TXN-202"],
            "date": ["2026-11-01", "2026-11-02"],
            "description": ["Coffee", "Metro"],
            "payment_method": ["Card", "Cash"],
        }
    )
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path


@pytest.fixture
def large_100k_csv_path(tmp_path: Path) -> Path:
    """Generate a deterministic 100,000-row CSV dataset to test PR-1 scale handling."""
    rng = np.random.default_rng(RANDOM_SEED)
    n_rows = 100_000

    categories = np.array(
        ["Food", "Transport", "Utilities", "Shopping", "Health", "Entertainment"]
    )
    payment_methods = np.array(["Card", "Cash", "Apple Pay", "Bank Transfer"])

    start_date = np.datetime64("2025-01-01")
    day_offsets = rng.integers(0, 365, size=n_rows)
    dates = pd.to_datetime(start_date + day_offsets.astype("timedelta64[D]")).strftime(
        "%Y-%m-%d"
    )

    amounts = np.round(rng.lognormal(mean=3.5, sigma=0.7, size=n_rows), 2)
    cat_indices = rng.integers(0, len(categories), size=n_rows)
    pay_indices = rng.integers(0, len(payment_methods), size=n_rows)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{i:06d}" for i in range(1, n_rows + 1)],
            "date": dates,
            "category": categories[cat_indices],
            "description": [f"Sample expense #{i}" for i in range(1, n_rows + 1)],
            "amount": amounts,
            "payment_method": payment_methods[pay_indices],
        }
    )

    csv_path = tmp_path / "expenses_100k.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path
