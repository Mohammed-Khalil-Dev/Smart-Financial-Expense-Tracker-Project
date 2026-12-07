"""Feature engineering and PyTorch Dataset/DataLoader pipelines for expense data."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split


def _get_logger(name: str = "smart_expense_tracker.pipelines") -> logging.Logger:
    """Configure and return a file logger writing to logs/app.log."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        file_handler = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FeatureEngineer:
    """Extracts cyclical date, rolling, categorical, and scaled numerical features."""

    REQUIRED_COLUMNS = ("date", "category", "amount")

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.scaler_params: Dict[str, Any] = {}
        self.feature_columns: List[str] = []
        self.is_fitted: bool = False
        self.logger = logger or _get_logger()

    def _validate_columns(self, data: pd.DataFrame) -> None:
        """Ensure incoming DataFrame is non-empty and has mandatory columns."""
        if data is None or data.empty:
            msg = "Input DataFrame is empty; cannot run feature engineering."
            self.logger.error(msg)
            raise ValueError(msg)

        missing = [col for col in self.REQUIRED_COLUMNS if col not in data.columns]
        if missing:
            msg = f"Missing required columns for FeatureEngineer: {missing}"
            self.logger.error(msg)
            raise ValueError(msg)

    def encode_cyclical_dates(self, data: pd.DataFrame) -> pd.DataFrame:
        """Encode day_of_week, month, and day_of_month using cyclical sin/cos."""
        df = data.copy()
        try:
            dt = pd.to_datetime(df["date"], errors="raise")
        except Exception as exc:
            msg = f"Failed to parse 'date' column into datetime: {exc}"
            self.logger.error(msg)
            raise ValueError(msg) from exc

        day_of_week = dt.dt.day_of_week.astype(np.float32)
        month = dt.dt.month.astype(np.float32)
        day_of_month = dt.dt.day.astype(np.float32)

        df["dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)
        df["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
        df["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
        df["dom_sin"] = np.sin(2.0 * np.pi * (day_of_month - 1.0) / 31.0)
        df["dom_cos"] = np.cos(2.0 * np.pi * (day_of_month - 1.0) / 31.0)
        return df

    def compute_rolling_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute lagged rolling spending statistics without target leakage."""
        df = data.copy()
        df["_parsed_date"] = pd.to_datetime(df["date"], errors="raise")
        df["_orig_order"] = np.arange(len(df))
        df = df.sort_values(by=["_parsed_date", "_orig_order"], kind="mergesort")

        amounts = pd.to_numeric(df["amount"], errors="raise").astype(np.float32)
        shifted = amounts.shift(1)
        df["rolling_mean_3"] = shifted.rolling(window=3, min_periods=1).mean()
        df["rolling_std_3"] = shifted.rolling(window=3, min_periods=1).std().fillna(0.0)

        df = df.sort_values(by="_orig_order", kind="mergesort").drop(
            columns=["_parsed_date", "_orig_order"]
        )
        return df

    def extract_target(self, data: pd.DataFrame) -> np.ndarray:
        """Extract target 'amount' column as a clean float32 NumPy vector."""
        self._validate_columns(data)
        target = pd.to_numeric(data["amount"], errors="raise").to_numpy(dtype=np.float32)
        if np.isnan(target).any() or np.isinf(target).any():
            msg = "Target 'amount' contains NaN or Inf values."
            self.logger.error(msg)
            raise ValueError(msg)
        return target

    def _build_feature_frame(
        self,
        data: pd.DataFrame,
        categories: List[str],
        payment_methods: List[str],
        rolling_fill_mean: float,
    ) -> pd.DataFrame:
        """Construct unscaled feature DataFrame with deterministic column ordering."""
        df = self.encode_cyclical_dates(data)
        df = self.compute_rolling_features(df)
        df["rolling_mean_3"] = df["rolling_mean_3"].fillna(rolling_fill_mean)
        df["rolling_std_3"] = df["rolling_std_3"].fillna(0.0)

        cat_series = df["category"].astype(str).str.strip()
        if "payment_method" in df.columns:
            pm_series = df["payment_method"].fillna("Unknown").astype(str).str.strip()
        else:
            pm_series = pd.Series(["Unknown"] * len(df), index=df.index)

        feature_dict: Dict[str, Any] = {
            "dow_sin": df["dow_sin"].to_numpy(dtype=np.float32),
            "dow_cos": df["dow_cos"].to_numpy(dtype=np.float32),
            "month_sin": df["month_sin"].to_numpy(dtype=np.float32),
            "month_cos": df["month_cos"].to_numpy(dtype=np.float32),
            "dom_sin": df["dom_sin"].to_numpy(dtype=np.float32),
            "dom_cos": df["dom_cos"].to_numpy(dtype=np.float32),
            "rolling_mean_3": df["rolling_mean_3"].to_numpy(dtype=np.float32),
            "rolling_std_3": df["rolling_std_3"].to_numpy(dtype=np.float32),
        }

        for cat in categories:
            feature_dict[f"cat_{cat}"] = (cat_series == cat).astype(np.float32).to_numpy()

        for pm in payment_methods:
            feature_dict[f"pm_{pm}"] = (pm_series == pm).astype(np.float32).to_numpy()

        return pd.DataFrame(feature_dict, index=df.index)

    def fit_transform(self, data: pd.DataFrame) -> np.ndarray:
        """Fit encoders and scalers strictly on training data and transform it."""
        self._validate_columns(data)

        categories = sorted(data["category"].astype(str).str.strip().unique().tolist())
        if "payment_method" in data.columns:
            payment_methods = sorted(
                data["payment_method"].fillna("Unknown").astype(str).str.strip().unique().tolist()
            )
        else:
            payment_methods = ["Unknown"]

        train_amount_mean = float(pd.to_numeric(data["amount"], errors="raise").mean())

        feat_df = self._build_feature_frame(
            data=data,
            categories=categories,
            payment_methods=payment_methods,
            rolling_fill_mean=train_amount_mean,
        )

        continuous_cols = ["rolling_mean_3", "rolling_std_3"]
        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}

        for col in continuous_cols:
            col_mean = float(feat_df[col].mean())
            col_std = float(feat_df[col].std(ddof=0))
            if col_std < 1e-8:
                col_std = 1.0
            means[col] = col_mean
            stds[col] = col_std
            feat_df[col] = (feat_df[col] - col_mean) / col_std

        self.feature_columns = list(feat_df.columns)
        self.scaler_params = {
            "categories": categories,
            "payment_methods": payment_methods,
            "rolling_fill_mean": train_amount_mean,
            "continuous_cols": continuous_cols,
            "means": means,
            "stds": stds,
        }
        self.is_fitted = True

        matrix = feat_df.to_numpy(dtype=np.float32)
        if np.isnan(matrix).any() or np.isinf(matrix).any():
            msg = "Engineered training feature matrix contains NaN or Inf values."
            self.logger.error(msg)
            raise ValueError(msg)

        self.logger.info(
            "FeatureEngineer fitted on %d rows with %d features.",
            matrix.shape[0],
            matrix.shape[1],
        )
        return matrix

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform validation or inference data using previously fitted parameters."""
        if not self.is_fitted:
            msg = "FeatureEngineer must be fitted via fit_transform() before calling transform()."
            self.logger.error(msg)
            raise RuntimeError(msg)

        self._validate_columns(data)

        feat_df = self._build_feature_frame(
            data=data,
            categories=self.scaler_params["categories"],
            payment_methods=self.scaler_params["payment_methods"],
            rolling_fill_mean=self.scaler_params["rolling_fill_mean"],
        )

        for col in self.scaler_params["continuous_cols"]:
            col_mean = self.scaler_params["means"][col]
            col_std = self.scaler_params["stds"][col]
            feat_df[col] = (feat_df[col] - col_mean) / col_std

        feat_df = feat_df[self.feature_columns]
        matrix = feat_df.to_numpy(dtype=np.float32)
        if np.isnan(matrix).any() or np.isinf(matrix).any():
            msg = "Transformed feature matrix contains NaN or Inf values."
            self.logger.error(msg)
            raise ValueError(msg)

        return matrix

    def save_artifacts(self, path: str) -> None:
        """Persist fitted scaler parameters and feature column names to JSON."""
        if not self.is_fitted:
            msg = "Cannot save artifacts before fitting FeatureEngineer."
            self.logger.error(msg)
            raise RuntimeError(msg)

        target_path = Path(path)
        if target_path.suffix != ".json":
            target_path.mkdir(parents=True, exist_ok=True)
            target_path = target_path / "feature_artifacts.json"
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "feature_columns": self.feature_columns,
            "scaler_params": self.scaler_params,
        }
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        self.logger.info("Saved FeatureEngineer artifacts to %s", target_path)


class ExpenseDataset(Dataset):
    """PyTorch Dataset wrapping engineered financial features and target amounts."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        feature_names: Optional[List[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or _get_logger()

        features_arr = np.asarray(features, dtype=np.float32)
        targets_arr = np.asarray(targets, dtype=np.float32)

        if features_arr.ndim != 2:
            msg = f"Expected 2D feature array, got shape {features_arr.shape}."
            self.logger.error(msg)
            raise ValueError(msg)

        if features_arr.shape[0] == 0:
            msg = "Cannot initialize ExpenseDataset with 0 samples."
            self.logger.error(msg)
            raise ValueError(msg)

        if features_arr.shape[0] != targets_arr.shape[0]:
            msg = (
                f"Feature count ({features_arr.shape[0]}) does not match "
                f"target count ({targets_arr.shape[0]})."
            )
            self.logger.error(msg)
            raise ValueError(msg)

        if np.isnan(features_arr).any() or np.isinf(features_arr).any():
            msg = "Features array contains NaN or Inf values."
            self.logger.error(msg)
            raise ValueError(msg)

        if np.isnan(targets_arr).any() or np.isinf(targets_arr).any():
            msg = "Targets array contains NaN or Inf values."
            self.logger.error(msg)
            raise ValueError(msg)

        self.features: torch.Tensor = torch.tensor(features_arr, dtype=torch.float32)
        self.targets: torch.Tensor = torch.tensor(targets_arr, dtype=torch.float32).view(-1, 1)
        self.feature_names: List[str] = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{i}" for i in range(features_arr.shape[1])]
        )

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]

    def get_input_dim(self) -> int:
        return int(self.features.shape[1])


class ExpenseDataLoaderFactory:
    """Creates deterministic train/validation PyTorch DataLoaders with batch guards."""

    def __init__(
        self,
        batch_size: int = 32,
        val_split: float = 0.2,
        random_seed: int = 42,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if not (0.0 < val_split < 1.0):
            raise ValueError("val_split must be strictly between 0 and 1.")

        self.batch_size: int = batch_size
        self.val_split: float = val_split
        self.random_seed: int = random_seed
        self.logger = logger or _get_logger()

    def _build_train_loader(self, train_data: Dataset) -> DataLoader:
        """Build training DataLoader while guarding against 1-sample remainder batches."""
        n_train = len(train_data)
        effective_bs = min(self.batch_size, max(1, n_train))
        drop_last = (n_train > effective_bs) and (n_train % effective_bs == 1)

        generator = torch.Generator()
        generator.manual_seed(self.random_seed)

        return DataLoader(
            train_data,
            batch_size=effective_bs,
            shuffle=True,
            drop_last=drop_last,
            generator=generator,
            num_workers=0,
        )

    def _build_val_loader(self, val_data: Dataset) -> DataLoader:
        """Build deterministic validation DataLoader."""
        n_val = len(val_data)
        effective_bs = min(self.batch_size, max(1, n_val))
        return DataLoader(
            val_data,
            batch_size=effective_bs,
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )

    def create_loaders(self, dataset: ExpenseDataset) -> Tuple[DataLoader, DataLoader]:
        """Split an ExpenseDataset 80/20 deterministically and return (train_loader, val_loader)."""
        total_len = len(dataset)
        if total_len < 2:
            msg = "ExpenseDataset must contain at least 2 samples for train/val split."
            self.logger.error(msg)
            raise ValueError(msg)

        set_global_seed(self.random_seed)

        val_len = max(1, int(round(total_len * self.val_split)))
        train_len = total_len - val_len
        if train_len < 1:
            train_len = total_len - 1
            val_len = 1

        generator = torch.Generator()
        generator.manual_seed(self.random_seed)

        train_subset, val_subset = random_split(
            dataset,
            [train_len, val_len],
            generator=generator,
        )

        train_loader = self._build_train_loader(train_subset)
        val_loader = self._build_val_loader(val_subset)

        self.logger.info(
            "Created DataLoaders: train_samples=%d (batch_size=%d, drop_last=%s), val_samples=%d",
            train_len,
            train_loader.batch_size,
            train_loader.drop_last,
            val_len,
        )
        return train_loader, val_loader

    def create_from_dataframe(
        self,
        df: pd.DataFrame,
        feature_engineer: Optional[FeatureEngineer] = None,
    ) -> Tuple[DataLoader, DataLoader, FeatureEngineer, ExpenseDataset, ExpenseDataset]:
        """Split raw/cleaned DataFrame 80/20 BEFORE fitting scalers/encoders (zero leakage)."""
        if df is None or len(df) < 2:
            msg = "DataFrame must have at least 2 rows for 80/20 train/validation split."
            self.logger.error(msg)
            raise ValueError(msg)

        set_global_seed(self.random_seed)
        rng = np.random.default_rng(self.random_seed)

        indices = np.arange(len(df))
        rng.shuffle(indices)

        val_len = max(1, int(round(len(df) * self.val_split)))
        train_len = len(df) - val_len
        if train_len < 1:
            train_len = len(df) - 1
            val_len = 1

        train_df = df.iloc[indices[:train_len]].reset_index(drop=True)
        val_df = df.iloc[indices[train_len:]].reset_index(drop=True)

        fe = feature_engineer or FeatureEngineer(logger=self.logger)
        X_train = fe.fit_transform(train_df)
        y_train = fe.extract_target(train_df)

        X_val = fe.transform(val_df)
        y_val = fe.extract_target(val_df)

        train_dataset = ExpenseDataset(
            X_train, y_train, feature_names=fe.feature_columns, logger=self.logger
        )
        val_dataset = ExpenseDataset(
            X_val, y_val, feature_names=fe.feature_columns, logger=self.logger
        )

        train_loader = self._build_train_loader(train_dataset)
        val_loader = self._build_val_loader(val_dataset)

        return train_loader, val_loader, fe, train_dataset, val_dataset


DataLoaderFactory = ExpenseDataLoaderFactory
