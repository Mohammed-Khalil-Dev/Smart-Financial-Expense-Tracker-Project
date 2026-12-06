import copy
import json
import re
import socket
from pathlib import Path
from typing import Any, Dict
from src.utils.logger import setup_logger

logger = setup_logger()

DEFAULT_CONFIG: Dict[str, Any] = {
    "app": {
        "title": "Smart Financial Expense Tracker",
        "version": "1.0.0"
    },
    "paths": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "output_dir": "outputs",
        "log_file": "logs/app.log",
        "save_to_outputs": True
    },
    "schema": {
        "required_columns": ["date", "category", "amount"],
        "optional_columns": ["transaction_id", "description", "payment_method"]
    },
    "cleaning": {
        "missing_value_strategy": "drop_critical",
        "outlier_iqr_multiplier": 1.5,
        "date_format": "%Y-%m-%d"
    },
    "visualization": {
        "color_palette": "viridis",
        "primary_color": "#2E86AB",
        "figure_dpi": 100,
        "export_dpi": 300,
        "figure_size": [10, 6]
    },
    "ml": {
        "random_seed": 42,
        "batch_size": 32,
        "epochs": 50,
        "learning_rate": 0.001
    }
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    path = Path(config_path)
    config = copy.deepcopy(DEFAULT_CONFIG)

    if not path.exists():
        logger.warning(f"Config file '{config_path}' not found. Falling back to safe defaults.")
        return config

    try:
        with path.open("r", encoding="utf-8") as f:
            user_config = json.load(f)

        if not isinstance(user_config, dict):
            raise ValueError("Config root must be a JSON object (dictionary).")

        config = _deep_merge(config, user_config)
        logger.info(f"Configuration loaded successfully from '{config_path}'.")

    except (json.JSONDecodeError, OSError, ValueError) as exc:
        logger.error(f"Failed to parse '{config_path}' ({exc}). Reverting to safe default config.")
        return copy.deepcopy(DEFAULT_CONFIG)

    return config


def sanitize_filename(filename: str, default_name: str = "export.csv") -> str:
    if not filename or not isinstance(filename, str):
        return default_name

    clean_name = Path(filename).name
    clean_name = clean_name.replace("..", "").replace("/", "").replace("\\", "")
    clean_name = re.sub(r"[^a-zA-Z0-9._-]", "_", clean_name).strip("._")

    return clean_name if clean_name else default_name


def verify_offline_mode() -> bool:
    try:
        test_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        peer = None
        try:
            peer = test_sock.getpeername()
        except OSError:
            peer = None
        finally:
            test_sock.close()
        return peer is None
    except Exception as exc:
        logger.error(f"Offline verification check encountered an error: {exc}")
        return False
