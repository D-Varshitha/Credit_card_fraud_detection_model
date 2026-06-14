"""Optuna objective function for LiteFraudNet hyperparameter tuning.

Each trial:
    1. Samples hyperparameters from the search space.
    2. Builds a fresh LiteFraudNet with those parameters.
    3. Trains for `training.epochs` epochs (with early stopping).
    4. Evaluates on the validation set.
    5. Returns val_pr_auc as the objective to maximise.
"""

import logging
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
# PyTorch 2.x AMP API

import optuna

from model.litefraudnet import LiteFraudNet
from training.metrics import compute_metrics
from training.trainer import EarlyStopping
from tuning.search_space import suggest_hyperparameters

logger = logging.getLogger(__name__)


def run_trial(
    trial: optuna.Trial,
    train_loader: DataLoader,
    val_loader: DataLoader,
    input_dim: int,
    tuning_config: Dict[str, Any],
    train_config: Dict[str, Any],
) -> float:
    """Optuna objective for a single trial.

    Args:
        trial:          Optuna Trial object.
        train_loader:   Training DataLoader.
        val_loader:     Validation DataLoader.
        input_dim:      Preprocessor output dimension.
        tuning_config:  Loaded tuning_config.yaml.
        train_config:   Loaded train_config.yaml (used for epochs / grad_clip).

    Returns:
        val_pr_auc: float — the metric to maximise.
    """
    params = suggest_hyperparameters(trial, tuning_config)
    logger.info("Trial %d — params: %s", trial.number, params)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Build fresh model with trial hyperparameters
    model = LiteFraudNet(
        input_dim=input_dim,
        hidden_dim=params["hidden_dim"],
        embedding_dim=params["embedding_dim"],
        dropout=params["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    early_stopping = EarlyStopping(
        patience=train_config.get("training", {}).get("early_stopping_patience", 5)
    )
    grad_clip = train_config.get("training", {}).get("grad_clip_norm", 1.0)
    epochs = params["local_epochs"]

    # ── Training loop ────────────────────────────────────────────────────
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).unsqueeze(1)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(X_batch)
                loss = F.binary_cross_entropy_with_logits(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

        # Evaluate after each epoch
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                probs = torch.sigmoid(model(X_batch)).squeeze().cpu().numpy()
                all_probs.extend(np.atleast_1d(probs).tolist())
                all_labels.extend(y_batch.numpy().tolist())

        val_metrics = compute_metrics(np.array(all_labels), np.array(all_probs))
        val_pr_auc = val_metrics["pr_auc"]

        # Optuna pruning: kill hopeless trials early
        trial.report(val_pr_auc, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        if early_stopping.step(val_pr_auc, model):
            break

    early_stopping.restore_best(model)

    # Final evaluation with best weights
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            probs = torch.sigmoid(model(X_batch)).squeeze().cpu().numpy()
            all_probs.extend(np.atleast_1d(probs).tolist())
            all_labels.extend(y_batch.numpy().tolist())

    final_metrics = compute_metrics(np.array(all_labels), np.array(all_probs))
    logger.info(
        "Trial %d → val_pr_auc=%.4f  val_roc_auc=%.4f  val_f1=%.4f",
        trial.number,
        final_metrics["pr_auc"],
        final_metrics["roc_auc"],
        final_metrics["f1"],
    )
    return final_metrics["pr_auc"]
