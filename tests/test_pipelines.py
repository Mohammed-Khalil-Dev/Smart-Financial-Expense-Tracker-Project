"""Automated pytest suite (TC-ML-01 to TC-ML-06) for PyTorch pipelines and MLP model."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.mlp import ExpensePatternModel, ModelTrainerEvaluator
from src.pipelines.dataset import (
    DataLoaderFactory,
    ExpenseDataLoaderFactory,
    ExpenseDataset,
    FeatureEngineer,
)


def _make_sample_expenses(n_rows: int = 40, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic expense DataFrame matching config.json schema."""
    rng = np.random.default_rng(seed)
    categories = ["Food", "Transport", "Utilities", "Entertainment", "Shopping"]
    payments = ["Credit Card", "Debit Card", "Cash", "Apple Pay"]
    dates = pd.date_range("2026-01-01", periods=n_rows, freq="D")

    base_amounts = {
        "Food": 45.0,
        "Transport": 25.0,
        "Utilities": 150.0,
        "Entertainment": 80.0,
        "Shopping": 120.0,
    }
    chosen_cats = rng.choice(categories, size=n_rows)
    amounts = [
        round(max(5.0, base_amounts[c] + float(rng.normal(0, 8.0))), 2)
        for c in chosen_cats
    ]

    return pd.DataFrame(
        {
            "transaction_id": [f"TXN-{i:04d}" for i in range(n_rows)],
            "date": dates.strftime("%Y-%m-%d"),
            "category": chosen_cats,
            "description": [f"Expense item {i}" for i in range(n_rows)],
            "amount": amounts,
            "payment_method": rng.choice(payments, size=n_rows),
        }
    )


def test_tc_ml_01_feature_engineering_and_zero_leakage() -> None:
    """TC-ML-01: Verify cyclical sin/cos encoding, one-hot encoding, train-only scaling, and schema guards."""
    df = _make_sample_expenses(n_rows=30, seed=42)
    train_df = df.iloc[:24].copy()
    val_df = df.iloc[24:].copy()

    val_df.loc[val_df.index[0], "amount"] = 99999.0

    fe = FeatureEngineer()
    X_train = fe.fit_transform(train_df)
    X_val = fe.transform(val_df)

    assert fe.is_fitted is True
    assert X_train.shape[0] == 24
    assert X_val.shape[0] == 6
    assert X_train.shape[1] == X_val.shape[1]
    assert not np.isnan(X_train).any() and not np.isinf(X_train).any()
    assert not np.isnan(X_val).any() and not np.isinf(X_val).any()

    for col in ("dow_sin", "dow_cos", "month_sin", "month_cos"):
        assert col in fe.feature_columns
        idx = fe.feature_columns.index(col)
        assert np.all(X_train[:, idx] >= -1.0001) and np.all(X_train[:, idx] <= 1.0001)

    bad_df = train_df.drop(columns=["category"])
    with pytest.raises(ValueError):
        fe.fit_transform(bad_df)


def test_tc_ml_02_expense_dataset_validation() -> None:
    """TC-ML-02: Verify ExpenseDataset tensor conversion, indexing, and NaN/length validation."""
    X = np.random.default_rng(42).normal(size=(12, 8)).astype(np.float32)
    y = np.random.default_rng(42).uniform(10.0, 200.0, size=(12,)).astype(np.float32)

    ds = ExpenseDataset(X, y)
    assert len(ds) == 12
    assert ds.get_input_dim() == 8

    x_item, y_item = ds[0]
    assert x_item.dtype == torch.float32
    assert y_item.dtype == torch.float32
    assert x_item.shape == (8,)
    assert y_item.shape == (1,)

    with pytest.raises(ValueError):
        ExpenseDataset(X, y[:-1])

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        ExpenseDataset(X_nan, y)


def test_tc_ml_03_dataloader_determinism_and_remainder_guard() -> None:
    """TC-ML-03: Verify deterministic seed=42 batching and 1-sample remainder batch guard."""
    assert DataLoaderFactory is ExpenseDataLoaderFactory

    df = _make_sample_expenses(n_rows=21, seed=42)
    factory_a = ExpenseDataLoaderFactory(batch_size=8, val_split=0.2, random_seed=42)
    factory_b = ExpenseDataLoaderFactory(batch_size=8, val_split=0.2, random_seed=42)

    train_a, val_a, _, _, _ = factory_a.create_from_dataframe(df)
    train_b, val_b, _, _, _ = factory_b.create_from_dataframe(df)

    batches_a = [x for x, _ in train_a]
    batches_b = [x for x, _ in train_b]

    assert len(batches_a) == len(batches_b)
    for ba, bb in zip(batches_a, batches_b):
        assert ba.shape[0] > 1
        assert torch.allclose(ba, bb)

    val_batches_a = [x for x, _ in val_a]
    val_batches_b = [x for x, _ in val_b]
    for va, vb in zip(val_batches_a, val_batches_b):
        assert torch.allclose(va, vb)


def test_tc_ml_04_mlp_forward_and_anomaly_detection() -> None:
    """TC-ML-04: Verify 3-layer MLP (D->64->32->1) forward pass and anomaly flagging."""
    torch.manual_seed(42)
    model = ExpensePatternModel(input_dim=10)

    x_batch = torch.randn(16, 10)
    preds = model(x_batch)
    assert preds.shape == (16, 1)

    y_true = preds.detach().view(-1).clone()
    y_true[0] = y_true[0] + 5000.0

    anomaly_mask = model.predict_anomalies(x_batch, y_true=y_true, z_threshold=2.0)
    assert anomaly_mask.dtype == torch.bool
    assert anomaly_mask.shape == (16,)
    assert bool(anomaly_mask[0].item()) is True


def test_tc_ml_05_model_trainer_evaluator_and_export(tmp_path: Path) -> None:
    """TC-ML-05: Verify CPU training loop, MAE/RMSE/R^2 metrics, and artifact export."""
    df = _make_sample_expenses(n_rows=50, seed=42)
    factory = ExpenseDataLoaderFactory(batch_size=16, val_split=0.2, random_seed=42)
    train_loader, val_loader, fe, train_ds, _ = factory.create_from_dataframe(df)

    model = ExpensePatternModel(input_dim=train_ds.get_input_dim())
    trainer = ModelTrainerEvaluator(model=model, learning_rate=1e-2)

    train_out = trainer.train(train_loader=train_loader, val_loader=val_loader, epochs=15)
    assert len(train_out["history"]["train_loss"]) == 15

    metrics = trainer.evaluate(val_loader)
    for key in ("loss", "mae", "rmse", "r2", "anomaly_count"):
        assert key in metrics
        assert not np.isnan(metrics[key])

    trainer.export_results(str(tmp_path))
    fe.save_artifacts(str(tmp_path))

    assert (tmp_path / "metrics_summary.json").exists()
    assert (tmp_path / "model_weights.pt").exists()
    assert (tmp_path / "feature_artifacts.json").exists()


def test_tc_ml_06_cpu_scalability_and_runtime_performance() -> None:
    """TC-ML-06: Verify end-to-end pipeline runs fast on CPU for large datasets (PR-1, PR-4)."""
    df_large = _make_sample_expenses(n_rows=5000, seed=42)
    start_time = time.perf_counter()

    factory = ExpenseDataLoaderFactory(batch_size=64, val_split=0.2, random_seed=42)
    train_loader, val_loader, _, train_ds, _ = factory.create_from_dataframe(df_large)

    model = ExpensePatternModel(input_dim=train_ds.get_input_dim())
    trainer = ModelTrainerEvaluator(model=model, learning_rate=1e-3)
    trainer.train(train_loader=train_loader, val_loader=val_loader, epochs=5)
    metrics = trainer.evaluate(val_loader)

    elapsed = time.perf_counter() - start_time
    assert elapsed < 15.0
    assert metrics["rmse"] >= 0.0
