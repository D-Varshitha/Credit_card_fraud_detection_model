"""PyTorch Dataset wrapper for fraud detection CSVs."""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class FraudDataset(Dataset):
    """Simple TensorDataset-style wrapper for fraud detection data.

    Args:
        X: Feature array of shape (N, D).
        y: Label array of shape (N,).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def load_splits(
    train_csv: str,
    preprocessor,
    val_csv: Optional[str] = None,
    val_split: float = 0.2,
    batch_size: int = 256,
    random_seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Load CSV, preprocess, split, and return DataLoaders.

    Args:
        train_csv:    Path to training CSV.
        preprocessor: Fitted StandalonePreprocessor instance.
        val_csv:      Optional separate validation CSV path.
        val_split:    Fraction of train data to use for validation (if val_csv absent).
        batch_size:   DataLoader batch size.
        random_seed:  Reproducibility seed.
        num_workers:  DataLoader workers (set 0 on Windows).

    Returns:
        (train_loader, val_loader)
    """
    df = pd.read_csv(train_csv)
    logger.info("Loaded training CSV: %s  rows=%d", train_csv, len(df))

    if val_csv and Path(val_csv).exists():
        df_val = pd.read_csv(val_csv)
        logger.info("Loaded validation CSV: %s  rows=%d", val_csv, len(df_val))
        X_tr, y_tr = preprocessor.transform(df)
        X_vl, y_vl = preprocessor.transform(df_val)
    else:
        X_all, y_all = preprocessor.transform(df)
        X_tr, X_vl, y_tr, y_vl = train_test_split(
            X_all, y_all, test_size=val_split, random_state=random_seed, stratify=y_all
        )

    train_loader = DataLoader(
        FraudDataset(X_tr, y_tr),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        FraudDataset(X_vl, y_vl),
        batch_size=512,
        shuffle=False,
        num_workers=num_workers,
    )

    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))
    return train_loader, val_loader
