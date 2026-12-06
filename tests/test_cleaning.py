from pathlib import Path
import pandas as pd
import pytest

from src.cleaning.loader import load_raw_csv
from src.cleaning.validator import (
    DEFAULT_REQUIRED_COLUMNS,
    validate_file_extension,
    validate_raw_input,
    validate_required_columns,
)
from src.cleaning.cleaner import clean_expenses


def test_load_raw_csv_success(tmp_path: Path) -> None:
    csv_file = tmp_path / "expenses.csv"
    csv_file.write_text(
        "date,category,amount,payment_method,merchant,description\n"
        "2026-05-01,Food,25.5,Card,Panda,Lunch\n",
        encoding="utf-8",
    )
    df = load_raw_csv(csv_file)
    assert len(df) == 1
    assert list(df.columns) == DEFAULT_REQUIRED_COLUMNS


def test_load_raw_csv_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_csv(tmp_path / "does_not_exist.csv")


def test_load_raw_csv_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_raw_csv(empty_file)


@pytest.mark.parametrize("bad_ext", [".xlsx", ".pdf", ".txt"])
def test_validate_file_extension_rejects_non_csv(bad_ext: str) -> None:
    with pytest.raises(ValueError):
        validate_file_extension(f"statement{bad_ext}")


def test_validate_required_columns_missing() -> None:
    df = pd.DataFrame({"date": ["2026-05-01"], "amount": [10.0]})
    with pytest.raises(ValueError):
        validate_required_columns(df, required_columns=DEFAULT_REQUIRED_COLUMNS)


def test_validate_raw_input_passes() -> None:
    df = pd.DataFrame(
        {
            "date": ["2026-05-01"],
            "category": ["Food"],
            "amount": [15.0],
            "payment_method": ["Cash"],
            "merchant": ["Store"],
            "description": ["Snack"],
        }
    )
    validated = validate_raw_input("sample.csv", df)
    assert len(validated) == 1


def test_clean_expenses_pipeline_and_save(tmp_path: Path) -> None:
    raw_df = pd.DataFrame(
        {
            "date": ["2026-05-01", "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "invalid-date"],
            "category": ["Food", "Food", None, "Transport", "Bills", "Food"],
            "amount": ["$20.00", "$20.00", "25.0", "30.0", "10000.0", "15.0"],
            "payment_method": ["Card", "Card", "Cash", "Card", "Card", "Cash"],
            "merchant": ["Panda", "Panda", "Albaik", "Uber", "STC", "Panda"],
            "description": ["Groceries", "Groceries", "Meal", "Ride", "Bill", "Bad row"],
        }
    )

    out_csv = tmp_path / "processed" / "cleaned_expenses.csv"
    cleaned = clean_expenses(raw_df, output_path=out_csv)

    assert out_csv.exists()
    assert len(cleaned) == 3
    assert cleaned["category"].tolist() == ["Food", "Uncategorized", "Transport"]
    assert cleaned["amount"].tolist() == [20.0, 25.0, 30.0]


def test_clean_expenses_empty_raises() -> None:
    with pytest.raises(ValueError):
        clean_expenses(pd.DataFrame())
