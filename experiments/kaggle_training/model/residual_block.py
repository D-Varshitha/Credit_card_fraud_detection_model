"""Standalone Residual Block for LiteFraudNet.

Copied from production src/models/Fed_model.py.
Intentionally isolated — do NOT import from production modules.

Structure:
    x_in → Linear → LayerNorm → GELU → Dropout → Linear → LayerNorm
         ↘━━━━━━━━━━━━━━━━━━━━━━ skip ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━↗
    x_out = GELU(x_in + block_output)
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Single residual block used inside LiteFraudNet.

    Args:
        dim:     Feature dimension (same for input and output — required for skip).
        dropout: Dropout probability applied between the two linear layers.
    """

    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))
