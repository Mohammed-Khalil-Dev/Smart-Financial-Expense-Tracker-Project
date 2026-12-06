import io
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from src.utils.config_loader import load_config, sanitize_filename


def save_to_outputs(file_name: str, data: bytes) -> None:
    """Persist an exported artifact into output_dir when enabled in config.json."""
    paths_cfg = load_config().get("paths", {})
    if not paths_cfg.get("save_to_outputs", True):
        return

    out_dir = Path(paths_cfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(file_name)
    (out_dir / safe_name).write_bytes(data)


def build_summary_report(
    filtered_df: pd.DataFrame,
    raw_row_count: int | None = None,
) -> str:
    """Build a plain-text analytical summary report (SRS FR-17)."""
    lines = [
        "SMART FINANCIAL EXPENSE TRACKER - FILTERED SUMMARY REPORT",
        "=" * 50,
        f"Filtered Records Exported: {len(filtered_df):,}",
    ]
    if raw_row_count is not None:
        lines.append(f"Original Raw Records:      {raw_row_count:,}")

    if "amount" in filtered_df.columns and not filtered_df.empty:
        lines.extend([
            "",
            "FILTERED SPENDING METRICS",
            "-" * 50,
            f"Total Spending:     ${filtered_df['amount'].sum():,.2f}",
            f"Mean Transaction:   ${filtered_df['amount'].mean():,.2f}",
            f"Median Transaction: ${filtered_df['amount'].median():,.2f}",
            f"Min Amount:         ${filtered_df['amount'].min():,.2f}",
            f"Max Amount:         ${filtered_df['amount'].max():,.2f}",
        ])

    if {"category", "amount"}.issubset(filtered_df.columns) and not filtered_df.empty:
        lines.extend(["", "FILTERED SPENDING BY CATEGORY", "-" * 50])
        categories_totals: pd.Series = (
            filtered_df.groupby("category")["amount"]
            .sum()
            .sort_values(ascending=False)
        )
        for cat, total in categories_totals.items():
            lines.append(f"- {cat}: ${total:,.2f}")

    return "\n".join(lines)


def figure_to_png_bytes(fig: Figure, dpi: int = 300) -> bytes:
    """Render a Matplotlib Figure into PNG bytes in memory (SDD Sec 5.2)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()