from pathlib import Path
from typing import Any
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_expenses(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        msg = "Cannot clean an empty or None DataFrame."
        logger.error(msg)
        raise ValueError(msg)


    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip().str.lower()
    initial_rows = len(cleaned)

    # 1. Remove duplicate rows
    cleaned = cleaned.drop_duplicates()

    # 2. Standardize text columns if present
    text_cols = [c for c in ["category", "payment_method", "merchant", "description"] if c in cleaned.columns]
    for col in text_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned.loc[cleaned[col] == "", col] = pd.NA

    # 3. Standardize date and numeric amount types
    if "date" in cleaned.columns:
        cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    if "amount" in cleaned.columns:
        if not pd.api.types.is_numeric_dtype(cleaned["amount"]):
            cleaned["amount"] = (
                cleaned["amount"]
                .astype(str)
                .str.replace(r"[^\d.\-]", "", regex=True)
                .replace("", np.nan)
            )
        cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")

    # 4. Handle missing values
    critical_cols = [c for c in ["date", "amount"] if c in cleaned.columns]
    if critical_cols:
        cleaned = cleaned.dropna(subset=critical_cols)

    if "category" in cleaned.columns:
        cleaned["category"] = cleaned["category"].fillna("Uncategorized")

    for col in [c for c in ["payment_method", "merchant", "description"] if c in cleaned.columns]:
        cleaned[col] = cleaned[col].fillna("Unknown")

    # 5. Detect and filter amount outliers via IQR
    iqr_multiplier = 1.5
    if isinstance(config, dict):
        cleaning_cfg = config.get("cleaning", {})
        if isinstance(cleaning_cfg, dict) and "outlier_iqr_multiplier" in cleaning_cfg:
            iqr_multiplier = float(cleaning_cfg["outlier_iqr_multiplier"])

    if "amount" in cleaned.columns and len(cleaned) >= 4:
        q1 = cleaned["amount"].quantile(0.25)
        q3 = cleaned["amount"].quantile(0.75)
        iqr = q3 - q1
        if pd.notna(iqr) and iqr > 0:
            lower_bound = q1 - iqr_multiplier * iqr
            upper_bound = q3 + iqr_multiplier * iqr
            cleaned = cleaned[(cleaned["amount"] >= lower_bound) & (cleaned["amount"] <= upper_bound)]

    cleaned = cleaned.reset_index(drop=True)

    # 6. Optionally save cleaned DataFrame to data/processed/
    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out_file, index=False, encoding="utf-8")
        logger.info("Saved cleaned DataFrame to '%s'", out_file)

    logger.info(
        "Cleaned expenses: initial_rows=%d, final_rows=%d",
        initial_rows,
        len(cleaned),
    )
    return cleaned
