from pathlib import Path
import logging
import pandas as pd
from pandas.errors import EmptyDataError, ParserError

logger = logging.getLogger(__name__)


def load_raw_csv(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        msg = f"Raw CSV file not found: {path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except EmptyDataError as exc:
        msg = f"Raw CSV file is empty or has no columns: {path}"
        logger.error(msg)
        raise ValueError(msg) from exc
    except (UnicodeDecodeError, ParserError, OSError) as exc:
        msg = f"Failed to read or parse CSV file '{path}': {exc}"
        logger.error(msg)
        raise ValueError(msg) from exc

    if df.empty:
        msg = f"Raw CSV file contains headers but no data rows: {path}"
        logger.error(msg)
        raise ValueError(msg)

    logger.info("Loaded raw CSV '%s' with shape %s", path, df.shape)
    return df
