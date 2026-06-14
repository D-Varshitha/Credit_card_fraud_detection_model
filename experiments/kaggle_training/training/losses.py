"""Custom loss functions for fraud detection training."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """Focal Loss for imbalanced classification.

    Down-weights easy negatives so the model focuses on hard fraud cases.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Weight for positive (fraud) class. Increase if fraud is rare.
        gamma: Focusing parameter. 0 = standard BCE; 2 is a common default.
        reduction: "mean" | "sum" | "none"
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  Raw model output (N, 1) or (N,)
            targets: Binary labels (N,) in {0, 1}
        """
        logits = logits.view(-1)
        targets = targets.view(-1)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convenience wrapper around BCEWithLogitsLoss.

    Args:
        logits:     Raw model output (N, 1) or (N,)
        targets:    Binary labels (N,)
        pos_weight: Optional weight for positive class (e.g. tensor([99.0]) for 1:99 imbalance)
    """
    return F.binary_cross_entropy_with_logits(
        logits.view(-1),
        targets.view(-1),
        pos_weight=pos_weight,
    )
