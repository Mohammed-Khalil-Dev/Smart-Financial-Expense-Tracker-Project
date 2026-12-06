import matplotlib.pyplot as plt
import pandas as pd

from src.cleaning.cleaner import clean_expenses
from src.cleaning.validator import validate_raw_input
from src.models.mlp import ExpensePatternModel, ModelTrainerEvaluator
from src.pipelines.dataset import ExpenseDataLoaderFactory
from src.ui.sidebar import apply_filters
from src.utils.export_helpers import build_summary_report, figure_to_png_bytes
from src.visualization.plots import compute_summary_kpis, plot_category_breakdown


def test_sidebar_apply_filters() -> None:
    df = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "category": ["Food", "Transport", "Food"],
        "amount": [20.0, 50.0, 100.0],
    })
    filtered = apply_filters(df, categories=["Food"], amount_range=(10.0, 60.0))
    assert len(filtered) == 1
    assert filtered["amount"].iloc[0] == 20.0


def test_export_helpers_report_and_png_bytes() -> None:
    df = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02"],
        "category": ["Food", "Utilities"],
        "amount": [30.0, 120.0],
    })
    report = build_summary_report(df, raw_row_count=5)
    assert "Filtered Records Exported: 2" in report
    assert "Original Raw Records:      5" in report
    assert "$150.00" in report

    fig = plot_category_breakdown(df)
    png_bytes = figure_to_png_bytes(fig, dpi=100)
    plt.close(fig)
    assert png_bytes.startswith(b"\x89PNG")


def test_end_to_end_pipeline_integration() -> None:
    raw_df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=15, freq="D").strftime("%Y-%m-%d"),
        "category": ["Food", "Transport", "Utilities"] * 5,
        "amount": [25.0, 40.0, 60.0, 30.0, 45.0] * 3,
    })

    validated = validate_raw_input("sample.csv", raw_df)
    cleaned = clean_expenses(validated)
    filtered = apply_filters(cleaned, categories=["Food", "Transport", "Utilities"], amount_range=(20.0, 70.0))

    kpis = compute_summary_kpis(filtered)
    assert kpis["transaction_count"] == len(filtered)

    factory = ExpenseDataLoaderFactory(batch_size=4, val_split=0.2, random_seed=42)
    train_loader, val_loader, _, train_ds, _ = factory.create_from_dataframe(filtered)
    model = ExpensePatternModel(input_dim=train_ds.get_input_dim())
    trainer = ModelTrainerEvaluator(model=model, learning_rate=0.001)
    result = trainer.train(train_loader, val_loader, epochs=2)

    assert "mae" in result["metrics"]
    assert "rmse" in result["metrics"]