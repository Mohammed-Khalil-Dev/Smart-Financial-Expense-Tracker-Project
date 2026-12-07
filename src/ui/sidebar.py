from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.cleaning.cleaner import clean_expenses
from src.cleaning.validator import validate_raw_input
from src.utils.logger import setup_logger

logger = setup_logger()


def render_sidebar(
    config: dict[str, Any] | None = None,
) -> tuple[list[str], tuple[float, float] | None]:
    """Render CSV uploader, run real validation/cleaning, and expose sidebar filters."""
    cfg = config or {}
    required_cols = cfg.get("schema", {}).get("required_columns")
    processed_dir = cfg.get("paths", {}).get("processed_dir", "data/processed")
    processed_csv_path = Path(processed_dir) / "cleaned_expenses.csv"

    st.sidebar.header("1. Upload Dataset")
    uploaded_file = st.sidebar.file_uploader("Choose an expense CSV file", type=["csv"])

    if uploaded_file is not None and uploaded_file.file_id != st.session_state.file_id:
        try:
            uploaded_file.seek(0)
            raw_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
            if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
                raise ValueError("The uploaded CSV file is empty.")

            validated_df = validate_raw_input(
                uploaded_file.name,
                raw_df,
                required_columns=required_cols,
            )
            cleaned_df = clean_expenses(
                validated_df,
                config=cfg,
                output_path=processed_csv_path,
            )
            if cleaned_df.empty:
                raise ValueError("No valid expense rows remained after data cleaning.")

            # Only update session state after the full pipeline succeeds
            st.session_state.raw_df = raw_df
            st.session_state.cleaned_df = cleaned_df
            st.session_state.file_id = uploaded_file.file_id
            st.session_state.ai_results = None
            st.sidebar.success(
                f"Loaded & cleaned {len(cleaned_df):,} rows (from {len(raw_df):,} raw rows)."
            )
        except Exception as exc:
            logger.error("Failed to process uploaded file '%s': %s", uploaded_file.name, exc)
            st.sidebar.error(f"Upload failed: {exc}")

    selected_categories: list[str] = []
    amount_range: tuple[float, float] | None = None

    df = st.session_state.cleaned_df
    if df is not None and not df.empty:
        st.sidebar.divider()
        st.sidebar.header("2. Filter Transactions")

        if "category" in df.columns:
            categories = sorted(str(category) for category in df["category"].dropna().unique())
            selected_categories = st.sidebar.multiselect(
                "Expense Categories", options=categories, default=categories
            )

        if "amount" in df.columns and pd.api.types.is_numeric_dtype(df["amount"]):
            min_amt = float(df["amount"].min())
            max_amt = float(df["amount"].max())
            if min_amt < max_amt:
                amount_range = st.sidebar.slider(
                    "Amount Range",
                    min_value=min_amt,
                    max_value=max_amt,
                    value=(min_amt, max_amt),
                )

    return selected_categories, amount_range


def apply_filters(
    df: pd.DataFrame,
    categories: list[str],
    amount_range: tuple[float, float] | None,
) -> pd.DataFrame:
    """Filter cleaned DataFrame based on active sidebar controls (FR-8)."""
    filtered = df.copy()
    if categories is not None and "category" in filtered.columns:
        filtered = filtered[filtered["category"].isin(categories)]
    if amount_range is not None and "amount" in filtered.columns:
        filtered = filtered[
            (filtered["amount"] >= amount_range[0]) & (filtered["amount"] <= amount_range[1])
        ]
    return filtered