from pathlib import Path
from typing import Iterable
import logging
import pandas as pd

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".csv"}
DEFAULT_REQUIRED_COLUMNS = [
    "date",
    "category",
    "amount",
    "payment_method",
    "merchant",
    "description",
]


def validate_file_extension(file_path: str | Path) -> None:
    suffix = Path(file_path).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        msg = (
            f"Unsupported file format '{suffix or 'unknown'}' for '{file_path}'. "
            "Only '.csv' files are supported."
        )
        logger.error(msg)
        raise ValueError(msg)


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str] | None = None,
) -> None:
    if df is None or df.empty:
        msg = "Validation failed: DataFrame is empty or None."
        logger.error(msg)
        raise ValueError(msg)

    expected = list(required_columns) if required_columns is not None else DEFAULT_REQUIRED_COLUMNS
    actual_cols = set(df.columns)
    missing_cols = [col for col in expected if col not in actual_cols]

    if missing_cols:
        msg = f"Missing required columns: {missing_cols}"
        logger.error(msg)
        raise ValueError(msg)

    logger.info("Schema validation passed with required columns: %s", expected)


def validate_raw_input(
    file_path: str | Path,
    df: pd.DataFrame,
    required_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    validate_file_extension(file_path)
    validate_required_columns(df, required_columns=required_columns)
    return df
