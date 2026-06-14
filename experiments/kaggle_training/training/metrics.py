"""Evaluation metrics for fraud detection.

Mirrors the production train_engine.py metric set.
All metrics return float values.
"""

import numpy as np
from typing import Dict
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute all fraud detection evaluation metrics.

    Args:
        y_true:    Ground truth binary labels (N,).
        y_prob:    Predicted probabilities in [0, 1] (N,).
        threshold: Decision threshold for binary classification.

    Returns:
        Dictionary with keys:
            accuracy, precision, recall, f1, roc_auc, pr_auc
    """
    y_pred = (y_prob >= threshold).astype(int)

    # Guard: roc_auc and pr_auc require both classes to be present
    n_classes = len(np.unique(y_true))

    metrics = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, y_prob)) if n_classes > 1 else 0.5,
        "pr_auc":    float(average_precision_score(y_true, y_prob)) if n_classes > 1 else 0.0,
    }
    return metrics


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the threshold that maximises F1 score.

    Args:
        y_true: Ground truth binary labels.
        y_prob: Predicted probabilities.

    Returns:
        Optimal threshold value in [0, 1].
    """
    best_f1 = 0.0
    best_threshold = 0.5
    for t in np.arange(0.1, 0.95, 0.01):
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(t)
    return best_threshold
