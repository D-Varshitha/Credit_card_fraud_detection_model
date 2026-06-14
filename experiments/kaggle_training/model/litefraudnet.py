"""LiteFraudNet — Standalone Implementation for Kaggle Training.

Architecture exactly mirrors the production model in src/models/Fed_model.py.
This file is intentionally self-contained — it does NOT import from the
production codebase so this workspace can run independently on Kaggle.

Architecture:
    Input (input_dim)
        └─► Projection: Linear(D→H) + LayerNorm + GELU + Dropout(0.10)
            └─► ResBlock 1: Linear(H→H→H) + skip + GELU
                └─► ResBlock 2: Linear(H→H→H) + skip + GELU
                    │
                    ├─► Embedding Head: Linear(H→E) + LN + L2Norm  → (N, E)
                    └─► Classification Head: Linear(H→H//4) + GELU
                                             + Dropout + Linear(H//4→1)  → (N, 1)

Where:
    D = input_dim  (default 64, matches preprocessing vector_size)
    H = hidden_dim (default 64)
    E = embedding_dim (default 32)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

from .residual_block import ResidualBlock


class LiteFraudNet(nn.Module):
    """Lightweight dual-head ResNet for fraud detection.

    Args:
        input_dim:     Preprocessed input vector size (default 64).
        hidden_dim:    Internal working dimension for projection + ResBlocks.
        embedding_dim: Output dimension of the KG embedding head.
        dropout:       Dropout rate inside ResBlocks and classification head.
    """

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim

        # ── Input Projection ──────────────────────────────────────────────
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )

        # ── Two Residual Blocks ───────────────────────────────────────────
        self.res_block1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res_block2 = ResidualBlock(hidden_dim, dropout=dropout)

        # ── Embedding Head (for KG / similarity) ──────────────────────────
        # No Dropout — deterministic vectors needed for cosine similarity.
        self.embedding_head = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

        # ── Classification Head ───────────────────────────────────────────
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),   # 64 → 16
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1),
        )

        self._init_weights()

    # ------------------------------------------------------------------
    # Weight Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Shared Backbone
    # ------------------------------------------------------------------

    def _backbone(self, x: torch.Tensor) -> torch.Tensor:
        """Projection + 2 residual blocks → (Batch, hidden_dim)."""
        x = self.projection(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        return x

    # ------------------------------------------------------------------
    # Forward Pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits. Use with BCEWithLogitsLoss during training.

        Args:
            x: (Batch, input_dim) preprocessed feature tensor.

        Returns:
            logits: (Batch, 1)
        """
        return self.classification_head(self._backbone(x))

    # ------------------------------------------------------------------
    # Embedding Extraction
    # ------------------------------------------------------------------

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised embeddings (unit hypersphere).

        Args:
            x: (N, input_dim)

        Returns:
            embeddings: (N, embedding_dim), L2-normalised float32.
        """
        emb = self.embedding_head(self._backbone(x))
        return F.normalize(emb, p=2, dim=-1)

    # ------------------------------------------------------------------
    # Inference Helper
    # ------------------------------------------------------------------

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return fraud probability in [0.0, 1.0]."""
        return torch.sigmoid(self.forward(x))

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # type: ignore[override]
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            f"LiteFraudNet("
            f"input={self.input_dim}, hidden={self.hidden_dim}, "
            f"emb={self.embedding_dim}, "
            f"params={total:,} total / {trainable:,} trainable)"
        )


def build_model(config: Dict[str, Any]) -> LiteFraudNet:
    """Instantiate LiteFraudNet from a config dict.

    Expected keys (all optional — defaults shown):
        model.hidden_dim      (int)   64
        model.embedding_dim   (int)   32
        model.dropout         (float) 0.20
        model.input_dim       (int)   64
    """
    model_cfg = config.get("model", config)
    return LiteFraudNet(
        input_dim=model_cfg.get("input_dim", 64),
        hidden_dim=model_cfg.get("hidden_dim", 64),
        embedding_dim=model_cfg.get("embedding_dim", 32),
        dropout=model_cfg.get("dropout", 0.20),
    )
