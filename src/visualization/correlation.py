import logging
from typing import Any, Dict, Optional

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .plots import EmptyDataError, _apply_styling

logger = logging.getLogger(__name__)


def plot_correlation_heatmap(
    df: pd.DataFrame, config: Optional[Dict[str, Any]] = None
) -> matplotlib.figure.Figure:
    if df is None or df.empty:
        logger.warning("Correlation heatmap aborted: empty DataFrame.")
        raise EmptyDataError("Cannot compute correlation on an empty dataset.")

    style = _apply_styling(config)
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    numeric_df = numeric_df.loc[:, numeric_df.nunique(dropna=True) > 1]

    fig, ax = plt.subplots(figsize=style["figsize"])

    if len(df) < 2 or numeric_df.shape[1] < 2:
        logger.info("Insufficient variance or rows for pairwise correlation matrix.")
        ax.text(
            0.5,
            0.5,
            "Insufficient numeric features or rows\nfor correlation analysis.",
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.set_title("Numerical Feature Correlation Heatmap")
        ax.axis("off")
        fig.tight_layout()
        return fig

    corr_matrix = numeric_df.corr(method="pearson")
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Heatmap")
    fig.tight_layout()
    return fig
