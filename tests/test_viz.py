import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.visualization.correlation import plot_correlation_heatmap
from src.visualization.exporter import export_figure, export_summary_csv
from src.visualization.plots import (
    EmptyDataError,
    compute_summary_kpis,
    plot_category_breakdown,
    plot_spending_distribution,
    plot_spending_trend,
)


@pytest.fixture
def sample_expense_df() -> pd.DataFrame:
    return pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4"],
        "date": pd.to_datetime(["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04"]),
        "category": ["Food", "Transport", "Food", "Utilities"],
        "description": ["Lunch", "Fuel", "Dinner", "Electricity"],
        "amount": [45.0, 120.0, 60.0, 250.0],
        "payment_method": ["Card", "Card", "Cash", "Transfer"],
    })


def test_tc_viz_01_compute_summary_kpis(sample_expense_df: pd.DataFrame) -> None:
    kpis = compute_summary_kpis(sample_expense_df)
    assert kpis["total_spending"] == 475.0
    assert kpis["mean_spending"] == 118.75
    assert kpis["median_spending"] == 90.0
    assert kpis["top_category"] == "Utilities"


def test_tc_viz_02_category_and_distribution_plots(sample_expense_df: pd.DataFrame) -> None:
    fig_cat = plot_category_breakdown(sample_expense_df)
    fig_dist = plot_spending_distribution(sample_expense_df)

    assert isinstance(fig_cat, matplotlib.figure.Figure)
    assert isinstance(fig_dist, matplotlib.figure.Figure)

    plt.close(fig_cat)
    plt.close(fig_dist)


def test_tc_viz_03_spending_trend_plot(sample_expense_df: pd.DataFrame) -> None:
    fig_trend = plot_spending_trend(sample_expense_df)
    assert isinstance(fig_trend, matplotlib.figure.Figure)
    plt.close(fig_trend)


def test_tc_viz_04_correlation_heatmap_and_edge_cases(sample_expense_df: pd.DataFrame) -> None:
    df_multi_num = sample_expense_df.copy()
    df_multi_num["day_of_week"] = [3, 4, 5, 6]

    fig_corr = plot_correlation_heatmap(df_multi_num)
    assert isinstance(fig_corr, matplotlib.figure.Figure)
    plt.close(fig_corr)

    fig_single = plot_correlation_heatmap(df_multi_num.iloc[:1])
    assert isinstance(fig_single, matplotlib.figure.Figure)
    plt.close(fig_single)


def test_tc_viz_05_empty_dataframe_raises_error() -> None:
    empty_df = pd.DataFrame(columns=["date", "category", "amount"])
    with pytest.raises(EmptyDataError):
        compute_summary_kpis(empty_df)
    with pytest.raises(EmptyDataError):
        plot_category_breakdown(empty_df)


def test_tc_viz_06_export_figure_and_memory_cleanup(
    sample_expense_df: pd.DataFrame, tmp_path
) -> None:
    cfg = {"output_dir": str(tmp_path), "save_to_outputs": True, "visualization": {"dpi": 100}}
    fig = plot_category_breakdown(sample_expense_df, config=cfg)
    fig_num = fig.number

    saved_png = export_figure(fig, "../unsafe_path/category_chart.png", config=cfg)
    assert tmp_path.joinpath("category_chart.png").exists()
    assert saved_png.endswith("category_chart.png")
    assert not plt.fignum_exists(fig_num)

    saved_csv = export_summary_csv(sample_expense_df, "summary.csv", config=cfg)
    assert tmp_path.joinpath("summary.csv").exists()
    assert saved_csv.endswith("summary.csv")
