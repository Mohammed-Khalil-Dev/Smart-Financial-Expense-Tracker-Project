import sys
from pathlib import Path

# Make project root (for `src.*` imports) and src/ui/ importable everywhere
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import streamlit as st

from src.ui import sidebar, state, tabs
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger


def main() -> None:
    config = load_config()
    setup_logger(log_file=config["paths"]["log_file"])
    app_title = config["app"]["title"]

    st.set_page_config(
        page_title=app_title,
        layout="wide",
    )
    state.init_session_state()

    st.title(app_title)
    st.caption(
        "Upload personal expense CSV records to clean, explore, and analyze spending patterns."
    )

    selected_categories, amount_range = sidebar.render_sidebar(config)

    if st.session_state.cleaned_df is None:
        st.info("Upload a CSV file from the sidebar to begin.")
        return

    filtered_df = sidebar.apply_filters(
        st.session_state.cleaned_df, selected_categories, amount_range
    )

    tab_overview, tab_visual_analytics, tab_ai, tab_export = st.tabs(
        ["Overview & Data", "Visual Analytics (EDA)", "AI Insights", "Export"]
    )

    with tab_overview:
        tabs.tab_overview(filtered_df=filtered_df)

    with tab_visual_analytics:
        figures = tabs.tab_visual_analytics(filtered_df=filtered_df, config=config)

    with tab_ai:
        tabs.tab_ai(filtered_df=filtered_df, config=config)

    with tab_export:
        tabs.tab_export(
            filtered_df=filtered_df,
            cleaned_df=st.session_state.cleaned_df,
            figures=figures,
            config=config,
        )

    # Release Matplotlib figures after both display and PNG byte export finish
    for fig in (figures or {}).values():
        plt.close(fig)


if __name__ == "__main__":
    main()