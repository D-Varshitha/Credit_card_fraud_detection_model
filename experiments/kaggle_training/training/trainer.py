"""Core Trainer class for LiteFraudNet.

Features:
  - GPU/CPU auto-detection
  - Mixed Precision Training (AMP) via torch.cuda.amp
  - PR-AUC based early stopping
  - Checkpoint saving (best + last)
  - Per-epoch metrics logging
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# PyTorch 2.x AMP API (torch.cuda.amp is deprecated)
from torch.utils.data import DataLoader

from .metrics import compute_metrics

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop training when PR-AUC stops improving.

    Args:
        patience:  Number of epochs with no improvement before stopping.
        min_delta: Minimum improvement to count as a gain.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = -float("inf")
        self.counter = 0
        self.best_state: Optional[Dict[str, torch.Tensor]] = None

    def step(self, pr_auc: float, model: nn.Module) -> bool:
        """Returns True if training should stop."""
        if pr_auc > self.best_value + self.min_delta:
            self.best_value = pr_auc
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


class Trainer:
    """Full training pipeline for LiteFraudNet.

    Args:
        model:           LiteFraudNet instance.
        config:          Full config dict (loaded from train_config.yaml).
        checkpoint_dir:  Directory where checkpoints are saved.
        outputs_dir:     Directory for metrics JSON output.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        checkpoint_dir: str = "experiments/kaggle_training/checkpoints",
        outputs_dir: str = "experiments/kaggle_training/outputs",
    ) -> None:
        # Device selection
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: %s", self.device)
        if self.device.type == "cuda":
            logger.info("GPU: %s", torch.cuda.get_device_name(0))

        self.model = model.to(self.device)
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.outputs_dir = Path(outputs_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 30)
        self.lr = train_cfg.get("learning_rate", 1e-3)
        self.weight_decay = train_cfg.get("weight_decay", 1e-4)
        self.grad_clip = train_cfg.get("grad_clip_norm", 1.0)
        self.use_amp = train_cfg.get("mixed_precision", True) and self.device.type == "cuda"
        patience = train_cfg.get("early_stopping_patience", 5)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self.scaler = torch.amp.GradScaler(device="cuda", enabled=self.use_amp)
        self.early_stopping = EarlyStopping(patience=patience)
        self.history: List[Dict[str, float]] = []

        logger.info(
            "Trainer ready — epochs=%d, lr=%.2e, AMP=%s",
            self.epochs, self.lr, self.use_amp,
        )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch and return mean loss."""
        self.model.train()
        total_loss = 0.0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device).unsqueeze(1)

            self.optimizer.zero_grad()

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(X_batch)
                loss = F.binary_cross_entropy_with_logits(logits, y_batch)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Evaluate model and return metrics dict."""
        self.model.eval()
        all_probs: List[float] = []
        all_labels: List[float] = []

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            logits = self.model(X_batch)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            all_probs.extend(np.atleast_1d(probs).tolist())
            all_labels.extend(y_batch.numpy().tolist())

        return compute_metrics(np.array(all_labels), np.array(all_probs))

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, tag: str) -> None:
        path = self.checkpoint_dir / f"{tag}.pt"
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "history": self.history,
        }, path)
        logger.info("Checkpoint saved: %s", path)

    def _save_metrics(self) -> None:
        metrics_path = self.outputs_dir / self.config.get(
            "outputs", {}
        ).get("metrics_file", "training_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(self.history, f, indent=2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict[str, float]:
        """Run the full training loop.

        Args:
            train_loader: DataLoader for training data.
            val_loader:   DataLoader for validation data.

        Returns:
            Best validation metrics dict.
        """
        logger.info("=" * 55)
        logger.info("Starting training — LiteFraudNet")
        logger.info("=" * 55)

        best_metrics: Dict[str, float] = {}

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_metrics = self._evaluate(val_loader)
            val_pr_auc = val_metrics["pr_auc"]

            row = {"epoch": epoch, "train_loss": round(train_loss, 6), **{
                f"val_{k}": round(v, 6) for k, v in val_metrics.items()
            }}
            self.history.append(row)

            logger.info(
                "Epoch %3d/%d | loss=%.4f | PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f",
                epoch, self.epochs, train_loss,
                val_pr_auc, val_metrics["roc_auc"], val_metrics["f1"],
            )

            # Save best checkpoint when PR-AUC improves
            stop = self.early_stopping.step(val_pr_auc, self.model)
            if self.early_stopping.counter == 0:
                best_metrics = val_metrics
                self._save_checkpoint("best_model")

            # Always save last checkpoint
            self._save_checkpoint("last_model")

            if stop:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        # Restore best weights
        self.early_stopping.restore_best(self.model)
        self._save_metrics()

        logger.info("=" * 55)
        logger.info("Training complete.")
        logger.info("Best PR-AUC: %.4f", best_metrics.get("pr_auc", 0.0))
        logger.info("=" * 55)

        return best_metrics
