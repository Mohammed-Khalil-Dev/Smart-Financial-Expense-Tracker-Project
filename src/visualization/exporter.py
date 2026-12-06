import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def _sanitize_filename(filename: str) -> str:
    base = os.path.basename(filename)
    safe = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return safe or "export_artifact"


def export_figure(
    fig: matplotlib.figure.Figure,
    filename: str,
    config: Optional[Dict[str, Any]] = None,
    close_fig: bool = True,
) -> Optional[str]:
    cfg = config or {}
    paths_cfg = cfg.get("paths", {})
    viz_cfg = cfg.get("visualization", {})
    save_enabled = cfg.get(
        "save_to_outputs",
        paths_cfg.get("save_to_outputs", viz_cfg.get("save_to_outputs", True)),
    )
    output_dir = cfg.get("output_dir", paths_cfg.get("output_dir", "outputs"))
    dpi = viz_cfg.get("export_dpi", viz_cfg.get("dpi", 300))

    safe_name = _sanitize_filename(filename)
    if not safe_name.lower().endswith(".png"):
        safe_name += ".png"

    full_path = Path(output_dir) / safe_name

    try:
        if not save_enabled:
            logger.info("Skipping disk export per config (save_to_outputs=False).")
            return None

        full_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(full_path, dpi=dpi, bbox_inches="tight")
        logger.info("Exported visualization figure to %s", full_path)
        return str(full_path)
    finally:
        if close_fig and fig is not None:
            plt.close(fig)


def export_summary_csv(
    df: pd.DataFrame,
    filename: str = "summary_report.csv",
    config: Optional[Dict[str, Any]] = None,
) -> str:
    cfg = config or {}
    paths_cfg = cfg.get("paths", {})
    output_dir = cfg.get("output_dir", paths_cfg.get("output_dir", "outputs"))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    safe_name = _sanitize_filename(filename)
    if not safe_name.lower().endswith(".csv"):
        safe_name += ".csv"

    full_path = out_path / safe_name
    df.to_csv(full_path, index=False, encoding="utf-8")
    logger.info("Exported CSV report to %s", full_path)
    return str(full_path)
