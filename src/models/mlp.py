"""Lightweight 3-layer PyTorch MLP model and CPU trainer/evaluator for expense analysis."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _get_model_logger(name: str = "smart_expense_tracker.models") -> logging.Logger:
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


class ExpensePatternModel(nn.Module):
    """3-layer feedforward MLP (D -> 64 -> 32 -> 1) for spending prediction and anomaly detection."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}.")

        self.input_dim: int = input_dim
        self.network: nn.Sequential = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass on input feature tensor of shape (B, D) -> (B, 1)."""
        return self.network(x)

    @torch.no_grad()
    def predict_anomalies(
        self,
        x: torch.Tensor,
        y_true: Optional[torch.Tensor] = None,
        z_threshold: float = 2.0,
    ) -> torch.Tensor:
        """Flag anomalous transactions via residual z-scores (or prediction z-scores if y_true is None)."""
        was_training = self.training
        self.eval()
        try:
            x_cpu = x.to(dtype=torch.float32, device="cpu")
            y_hat = self.forward(x_cpu).view(-1)

            if y_true is not None:
                y_target = y_true.to(dtype=torch.float32, device="cpu").view(-1)
                if y_target.shape[0] != y_hat.shape[0]:
                    raise ValueError(
                        f"Batch size mismatch between x ({y_hat.shape[0]}) and y_true ({y_target.shape[0]})."
                    )
                scores = torch.abs(y_target - y_hat)
            else:
                scores = torch.abs(y_hat - y_hat.mean())

            if scores.numel() <= 1:
                return torch.zeros(scores.shape[0], dtype=torch.bool)

            mean_score = scores.mean()
            std_score = scores.std(unbiased=False)
            if float(std_score) < 1e-8:
                return torch.zeros(scores.shape[0], dtype=torch.bool)

            z_scores = (scores - mean_score) / (std_score + 1e-8)
            return z_scores > z_threshold
        finally:
            if was_training:
                self.train()


class ModelTrainerEvaluator:
    """Trains ExpensePatternModel on CPU, evaluates MAE/RMSE/R^2, and exports artifacts."""

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.model: nn.Module = model.to(self.device)
        self.optimizer: torch.optim.Optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate
        )
        self.criterion: nn.Module = nn.HuberLoss()
        self.logger: logging.Logger = logger or _get_model_logger()

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
        }
        self.last_metrics: Dict[str, Any] = {}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 25,
    ) -> Dict[str, Any]:
        """Execute CPU training loop using Adam optimizer and Huber loss."""
        if epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if len(train_loader) == 0:
            msg = "train_loader is empty; cannot train ExpensePatternModel."
            self.logger.error(msg)
            raise ValueError(msg)

        self.history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            total_samples = 0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device, dtype=torch.float32)
                y_batch = y_batch.to(self.device, dtype=torch.float32).view(-1, 1)

                self.optimizer.zero_grad()
                preds = self.model(x_batch)
                loss = self.criterion(preds, y_batch)
                loss.backward()
                self.optimizer.step()

                batch_len = x_batch.size(0)
                running_loss += float(loss.item()) * batch_len
                total_samples += batch_len

            epoch_train_loss = running_loss / max(1, total_samples)
            self.history["train_loss"].append(epoch_train_loss)

            if val_loader is not None and len(val_loader) > 0:
                val_metrics = self.evaluate(val_loader)
                self.history["val_loss"].append(val_metrics["loss"])
            else:
                val_metrics = {}

            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                self.logger.info(
                    "Epoch %d/%d | train_loss=%.4f | val_metrics=%s",
                    epoch,
                    epochs,
                    epoch_train_loss,
                    val_metrics,
                )

        if val_loader is not None and len(val_loader) > 0:
            self.last_metrics = self.evaluate(val_loader)
        else:
            self.last_metrics = self.evaluate(train_loader)

        result: Dict[str, Any] = {
            "epochs": epochs,
            "history": self.history,
            "metrics": self.last_metrics,
        }
        return result

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Compute Huber loss, MAE, RMSE, R^2, and anomaly count on a DataLoader."""
        if len(loader) == 0:
            msg = "Evaluation DataLoader is empty."
            self.logger.error(msg)
            raise ValueError(msg)

        self.model.eval()
        all_x: List[torch.Tensor] = []
        all_y_true: List[torch.Tensor] = []
        all_y_pred: List[torch.Tensor] = []
        total_loss = 0.0
        total_samples = 0

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(self.device, dtype=torch.float32)
            y_batch = y_batch.to(self.device, dtype=torch.float32).view(-1, 1)

            preds = self.model(x_batch)
            loss = self.criterion(preds, y_batch)

            batch_len = x_batch.size(0)
            total_loss += float(loss.item()) * batch_len
            total_samples += batch_len

            all_x.append(x_batch.cpu())
            all_y_true.append(y_batch.view(-1).cpu())
            all_y_pred.append(preds.view(-1).cpu())

        x_cat = torch.cat(all_x, dim=0)
        y_true_np = torch.cat(all_y_true, dim=0).numpy()
        y_pred_np = torch.cat(all_y_pred, dim=0).numpy()

        mae = float(np.mean(np.abs(y_true_np - y_pred_np)))
        rmse = float(np.sqrt(np.mean((y_true_np - y_pred_np) ** 2)))

        ss_res = float(np.sum((y_true_np - y_pred_np) ** 2))
        ss_tot = float(np.sum((y_true_np - np.mean(y_true_np)) ** 2))
        r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-8 else 0.0

        anomaly_count = 0
        if hasattr(self.model, "predict_anomalies"):
            anomalies = self.model.predict_anomalies(
                x_cat, y_true=torch.tensor(y_true_np, dtype=torch.float32)
            )
            anomaly_count = int(anomalies.sum().item())

        metrics: Dict[str, float] = {
            "loss": total_loss / max(1, total_samples),
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "anomaly_count": float(anomaly_count),
        }
        self.last_metrics = metrics
        return metrics

    def export_results(self, path: str = "outputs") -> None:
        """Save metrics_summary.json and model_weights.pt to the specified output directory."""
        target = Path(path)
        if target.suffix == ".json":
            output_dir = target.parent if str(target.parent) != "" else Path("outputs")
            metrics_path = target
        else:
            output_dir = target
            metrics_path = output_dir / "metrics_summary.json"

        output_dir.mkdir(parents=True, exist_ok=True)
        weights_path = output_dir / "model_weights.pt"

        summary_payload = {
            "metrics": self.last_metrics,
            "history": self.history,
        }
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        torch.save(self.model.state_dict(), weights_path)
        self.logger.info(
            "Exported metrics to %s and model weights to %s",
            metrics_path,
            weights_path,
        )
