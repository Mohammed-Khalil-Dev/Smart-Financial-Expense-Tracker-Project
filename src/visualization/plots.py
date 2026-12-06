import logging
from typing import Any, Dict, Optional

import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


class EmptyDataError(ValueError):
    pass


def _apply_styling(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    viz_cfg = (config or {}).get("visualization", {})
    palette = viz_cfg.get("color_palette", viz_cfg.get("palette", "viridis"))
    font_size = viz_cfg.get("font_size", 10)
    figsize = tuple(viz_cfg.get("figure_size", viz_cfg.get("figsize", [10, 6])))
    dpi = viz_cfg.get("figure_dpi", viz_cfg.get("dpi", 100))

    sns.set_theme(style="whitegrid", palette=palette)
    plt.rcParams.update({
        "font.size": font_size,
        "axes.titlesize": font_size + 2,
        "axes.labelsize": font_size,
        "figure.dpi": dpi,
    })
    return {"palette": palette, "figsize": figsize, "dpi": dpi}


def _validate_dataframe(df: pd.DataFrame, required_cols: list[str]) -> None:
    if df is None or df.empty:
        logger.warning("Visualization aborted: received empty DataFrame.")
        raise EmptyDataError("Cannot generate visualization from an empty dataset.")

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        logger.warning("Visualization aborted: missing columns %s", missing)
        raise ValueError(f"Missing required columns for visualization: {missing}")


def compute_summary_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    _validate_dataframe(df, ["amount", "category"])

    amounts = pd.to_numeric(df["amount"], errors="coerce").dropna()
    if amounts.empty:
        raise EmptyDataError("No valid numeric values in 'amount' column.")

    category_totals = df.groupby("category")["amount"].sum()
    top_category = str(category_totals.idxmax()) if not category_totals.empty else "N/A"
    top_category_amount = float(category_totals.max()) if not category_totals.empty else 0.0

    return {
        "total_spending": round(float(amounts.sum()), 2),
        "mean_spending": round(float(amounts.mean()), 2),
        "median_spending": round(float(amounts.median()), 2),
        "transaction_count": int(len(df)),
        "top_category": top_category,
        "top_category_amount": round(top_category_amount, 2),
    }


def plot_category_breakdown(
    df: pd.DataFrame, config: Optional[Dict[str, Any]] = None
) -> matplotlib.figure.Figure:
    _validate_dataframe(df, ["category", "amount"])
    style = _apply_styling(config)

    cat_summary = (
        df.groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values(by="amount", ascending=False)
    )

    fig, ax = plt.subplots(figsize=style["figsize"])
    sns.barplot(
        data=cat_summary,
        x="category",
        y="amount",
        hue="category",
        palette=style["palette"],
        legend=False,
        ax=ax,
    )
    ax.set_title("Total Spending by Category")
    ax.set_xlabel("Expense Category")
    ax.set_ylabel("Total Amount")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def plot_spending_distribution(
    df: pd.DataFrame, config: Optional[Dict[str, Any]] = None
) -> matplotlib.figure.Figure:
    _validate_dataframe(df, ["amount"])
    style = _apply_styling(config)

    fig, ax = plt.subplots(figsize=style["figsize"])
    sns.histplot(data=df, x="amount", bins=20, kde=True, ax=ax)
    ax.set_title("Transaction Amount Distribution")
    ax.set_xlabel("Amount")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    return fig


def plot_spending_trend(
    df: pd.DataFrame, config: Optional[Dict[str, Any]] = None
) -> matplotlib.figure.Figure:
    _validate_dataframe(df, ["date", "amount"])
    style = _apply_styling(config)

    trend_df = df.copy()
    trend_df["date"] = pd.to_datetime(trend_df["date"], errors="coerce")
    trend_df = trend_df.dropna(subset=["date"]).sort_values("date")

    if trend_df.empty:
        raise EmptyDataError("No valid dates available to plot spending trend.")

    daily_spend = trend_df.groupby("date", as_index=False)["amount"].sum()

    fig, ax = plt.subplots(figsize=style["figsize"])
    sns.lineplot(data=daily_spend, x="date", y="amount", marker="o", ax=ax)
    ax.set_title("Spending Trend Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Spending")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig
