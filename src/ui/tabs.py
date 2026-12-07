from typing import Any

import pandas as pd
import streamlit as st
import torch
from matplotlib import figure

from src.models.mlp import ExpensePatternModel, ModelTrainerEvaluator
from src.pipelines.dataset import ExpenseDataLoaderFactory
from src.utils.export_helpers import (
    build_summary_report,
    figure_to_png_bytes,
    save_to_outputs,
)
from src.utils.logger import setup_logger
from src.visualization.correlation import plot_correlation_heatmap
from src.visualization.plots import (
    EmptyDataError,
    compute_summary_kpis,
    plot_category_breakdown,
    plot_spending_distribution,
    plot_spending_trend,
)

logger = setup_logger()


def tab_overview(filtered_df: pd.DataFrame) -> None:
    """Display summary KPI metrics and interactive filtered transactions table."""
    if filtered_df.empty:
        st.warning("No transactions match the current sidebar filters.")
        return

    try:
        kpis = compute_summary_kpis(filtered_df)
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.metric("Total Spending", f"${kpis['total_spending']:,.2f}")
        r1c2.metric("Mean Transaction", f"${kpis['mean_spending']:,.2f}")
        r1c3.metric("Median Transaction", f"${kpis['median_spending']:,.2f}")

        r2c1, r2c2 = st.columns([1, 2])
        r2c1.metric("Records", f"{kpis['transaction_count']:,}")
        r2c2.metric("Top Category", kpis["top_category"])
    except (EmptyDataError, ValueError) as exc:
        logger.warning("Overview KPI calculation skipped: %s", exc)
        st.warning(str(exc))

    st.dataframe(filtered_df, use_container_width=True)


def tab_visual_analytics(
    filtered_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, figure.Figure]:
    """Render 2x2 EDA charts via src/visualization/ and return Figures for export."""
    figures: dict[str, figure.Figure] = {}

    if filtered_df.empty:
        st.warning("No transactions match the current filters to visualize.")
        return figures

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.subheader("Spending by Category")
        try:
            fig_cat = plot_category_breakdown(filtered_df, config=config)
            st.pyplot(fig_cat, use_container_width=True)
            figures["Category Breakdown"] = fig_cat
        except (EmptyDataError, ValueError) as exc:
            st.warning(f"Category chart unavailable: {exc}")

    with row1_col2:
        st.subheader("Spending Over Time")
        try:
            fig_trend = plot_spending_trend(filtered_df, config=config)
            st.pyplot(fig_trend, use_container_width=True)
            figures["Spending Trend"] = fig_trend
        except (EmptyDataError, ValueError) as exc:
            st.warning(f"Trend chart unavailable: {exc}")

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.subheader("Transaction Amount Distribution")
        try:
            fig_dist = plot_spending_distribution(filtered_df, config=config)
            st.pyplot(fig_dist, use_container_width=True)
            figures["Spending Distribution"] = fig_dist
        except (EmptyDataError, ValueError) as exc:
            st.warning(f"Distribution chart unavailable: {exc}")

    with row2_col2:
        st.subheader("Feature Correlation Heatmap")
        try:
            corr_df = filtered_df.copy()
            if "date" in corr_df.columns:
                parsed_dates = pd.to_datetime(corr_df["date"], errors="coerce")
                corr_df["day_of_week"] = parsed_dates.dt.day_of_week
                corr_df["month"] = parsed_dates.dt.month
            fig_corr = plot_correlation_heatmap(corr_df, config=config)
            st.pyplot(fig_corr, use_container_width=True)
            figures["Correlation Heatmap"] = fig_corr
        except (EmptyDataError, ValueError) as exc:
            st.warning(f"Correlation heatmap unavailable: {exc}")

    return figures


def tab_ai(
    filtered_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> None:
    """Train the CPU PyTorch MLP on filtered data and display metrics and anomalies."""
    st.subheader("Expense Pattern & Anomaly Detection (PyTorch MLP)")

    cfg = config or {}
    ml_cfg = cfg.get("ml", {})
    paths_cfg = cfg.get("paths", {})

    if filtered_df is None or len(filtered_df) < 10:
        st.warning("At least 10 filtered transactions are required to train the AI model.")
        return

    run_clicked = st.button("Run AI Expense Analysis", type="primary")
    if run_clicked:
        try:
            with st.spinner("Engineering features and training PyTorch MLP on CPU..."):
                factory = ExpenseDataLoaderFactory(
                    batch_size=int(ml_cfg.get("batch_size", 32)),
                    val_split=0.2,
                    random_seed=int(ml_cfg.get("random_seed", 42)),
                )
                train_loader, val_loader, fe, train_ds, _ = factory.create_from_dataframe(
                    filtered_df
                )

                model = ExpensePatternModel(input_dim=train_ds.get_input_dim())
                trainer = ModelTrainerEvaluator(
                    model=model,
                    learning_rate=float(ml_cfg.get("learning_rate", 0.001)),
                )
                train_out = trainer.train(
                    train_loader=train_loader,
                    val_loader=val_loader,
                    epochs=int(ml_cfg.get("epochs", 50)),
                )

                # Flag anomalies across all active filtered transactions
                x_all = torch.tensor(fe.transform(filtered_df), dtype=torch.float32)
                y_all = torch.tensor(fe.extract_target(filtered_df), dtype=torch.float32)
                anomaly_mask = (
                    model.predict_anomalies(x_all, y_true=y_all, z_threshold=2.0)
                    .cpu()
                    .numpy()
                )
                anomalies_df = filtered_df.loc[anomaly_mask].copy()

                if paths_cfg.get("save_to_outputs", True):
                    output_dir = paths_cfg.get("output_dir", "outputs")
                    trainer.export_results(output_dir)
                    fe.save_artifacts(output_dir)

                st.session_state.ai_results = {
                    "metrics": train_out["metrics"],
                    "history": train_out["history"],
                    "anomalies_df": anomalies_df,
                    "sample_count": len(filtered_df),
                    "feature_count": train_ds.get_input_dim(),
                }
        except Exception as exc:
            logger.error("AI model execution failed: %s", exc)
            st.error(f"AI analysis failed: {exc}")
            return

    results = st.session_state.get("ai_results")
    if not results:
        st.info("Click **Run AI Expense Analysis** to train the PyTorch MLP and detect anomalies.")
        return

    metrics = results["metrics"]
    anomalies_df = results["anomalies_df"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validation MAE", f"${metrics['mae']:,.2f}")
    c2.metric("Validation RMSE", f"${metrics['rmse']:,.2f}")
    c3.metric("Validation R²", f"{metrics['r2']:.3f}")
    c4.metric("Flagged Anomalies", f"{len(anomalies_df):,}")

    st.caption(
        f"Trained on {results['sample_count']:,} transactions with "
        f"{results['feature_count']} engineered features (CPU-only PyTorch MLP)."
    )

    history_df = pd.DataFrame(results["history"])
    if not history_df.empty:
        st.markdown("**Training vs. Validation Loss (Huber Loss)**")
        st.line_chart(history_df)

    st.markdown("**Flagged Anomalous Transactions**")
    if anomalies_df.empty:
        st.success("No unusually high-residual spending anomalies detected.")
    else:
        st.dataframe(anomalies_df, use_container_width=True)


def tab_export(
    filtered_df: pd.DataFrame,
    cleaned_df: pd.DataFrame | None = None,
    figures: dict[str, figure.Figure] | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Render download controls for CSV datasets, summary report, and PNG charts."""
    st.subheader("Download Processed Data & Reports")
    export_dpi = int((config or {}).get("visualization", {}).get("export_dpi", 300))

    # 1. Dataset & Summary Report Downloads (3 side-by-side buttons)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Filtered Dataset**")
        filtered_csv = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered CSV",
            data=filtered_csv,
            file_name="filtered_expenses.csv",
            mime="text/csv",
            key="dl_filtered_expenses",
            on_click=save_to_outputs,
            args=("filtered_expenses.csv", filtered_csv),
            disabled=filtered_df.empty,
            use_container_width=True,
        )

    with col2:
        st.markdown("**Full Cleaned Dataset**")
        full_df = cleaned_df if cleaned_df is not None else filtered_df
        full_csv = full_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Cleaned CSV",
            data=full_csv,
            file_name="cleaned_expenses.csv",
            key="dl_cleaned_expenses",
            on_click=save_to_outputs,
            args=("cleaned_expenses.csv", full_csv),
            mime="text/csv",
            disabled=full_df.empty,
            use_container_width=True,
        )

    with col3:
        st.markdown("**Analytical Summary**")
        raw_df = st.session_state.get("raw_df")
        raw_count = len(raw_df) if isinstance(raw_df, pd.DataFrame) else None
        report_bytes = build_summary_report(filtered_df, raw_count).encode("utf-8")
        st.download_button(
            label="Download Summary Report",
            data=report_bytes,
            file_name="expense_summary_report.txt",
            mime="text/plain",
            key="dl_expense_summary_report",
            on_click=save_to_outputs,
            args=("expense_summary_report.txt", report_bytes),
            disabled=filtered_df.empty,
            use_container_width=True,
        )

    st.divider()

    # 2. Chart / Figure PNG Downloads
    st.markdown("**Export Generated Charts (High-DPI PNG)**")
    if not figures:
        st.info("No charts are available to export for the current selection.")
        return

    chart_cols = st.columns(2)
    for idx, (chart_name, fig) in enumerate(figures.items()):
        acceptable_file_name = chart_name.lower().replace(" ", "_")
        png_bytes = figure_to_png_bytes(fig, dpi=export_dpi)
        with chart_cols[idx % 2]:
            st.download_button(
                label=f"Download {chart_name} (.png)",
                data=png_bytes,
                file_name=f"{acceptable_file_name}.png",
                mime="image/png",
                key=f"dl_{acceptable_file_name}",
                on_click=save_to_outputs,
                args=(f"{acceptable_file_name}.png", png_bytes),
                use_container_width=True,
            )