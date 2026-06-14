"""Standalone preprocessing pipeline for the Kaggle training workspace.

Mirrors the logic of production src/data/preprocess.py.
Does NOT import from production modules.

Pipeline:
    CSV → numeric impute (median) + RobustScaler/StandardScaler
        → categorical impute (mode) + OneHotEncoder
        → pad with zeros to reach vector_size
        → PCA reduction if wider than vector_size
        → float32 ndarray of shape (N, vector_size)
"""

import logging
import pickle
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)


class StandalonePreprocessor:
    """Domain-agnostic preprocessor for fraud detection experiments.

    Usage::

        prep = StandalonePreprocessor(
            numeric_cols=["V1", ..., "V28", "Amount"],
            categorical_cols=[],
            target_col="Class",
            vector_size=64,
            scaler_type="robust",
        )
        prep.fit(df_train)
        X_tr, y_tr = prep.transform(df_train)
        X_vl, y_vl = prep.transform(df_val)
        prep.save("preprocessor.pkl")

    If ``numeric_cols`` and ``categorical_cols`` are both empty lists,
    the preprocessor auto-detects all numeric columns and treats them
    as numeric features (safe default for Kaggle credit-card dataset).
    """

    def __init__(
        self,
        numeric_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        target_col: str = "Class",
        vector_size: int = 64,
        scaler_type: str = "robust",
    ) -> None:
        self.numeric_cols = numeric_cols or []
        self.categorical_cols = categorical_cols or []
        self.target_col = target_col
        self.vector_size = vector_size
        self.scaler_type = scaler_type

        self._pipeline: Optional[Pipeline] = None
        self._pca: Optional[PCA] = None
        self._raw_dim: int = 0
        self._fitted = False

    # ------------------------------------------------------------------
    # Auto-detection
    # ------------------------------------------------------------------

    def _detect_columns(self, df: pd.DataFrame) -> None:
        """Auto-detect numeric / categorical columns if not provided."""
        feature_cols = [c for c in df.columns if c != self.target_col]

        if not self.numeric_cols and not self.categorical_cols:
            self.numeric_cols = df[feature_cols].select_dtypes(
                include=["number"]
            ).columns.tolist()
            self.categorical_cols = df[feature_cols].select_dtypes(
                exclude=["number"]
            ).columns.tolist()

        # Filter out target if user accidentally included it
        self.numeric_cols = [c for c in self.numeric_cols if c != self.target_col]
        self.categorical_cols = [c for c in self.categorical_cols if c != self.target_col]

        logger.info(
            "Columns → numeric: %d, categorical: %d",
            len(self.numeric_cols),
            len(self.categorical_cols),
        )

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "StandalonePreprocessor":
        """Fit the preprocessing pipeline on training data.

        Args:
            df: Raw training DataFrame (must contain target_col).

        Returns:
            self (for method chaining)
        """
        self._detect_columns(df)

        scaler = RobustScaler() if self.scaler_type == "robust" else StandardScaler()

        transformers = []

        if self.numeric_cols:
            numeric_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ])
            transformers.append(("num", numeric_pipe, self.numeric_cols))

        if self.categorical_cols:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            transformers.append(("cat", cat_pipe, self.categorical_cols))

        if not transformers:
            raise ValueError("No feature columns found. Check numeric_cols / categorical_cols.")

        self._pipeline = Pipeline([
            ("ct", ColumnTransformer(transformers=transformers, remainder="drop")),
        ])

        X_raw = self._pipeline.fit_transform(df)
        self._raw_dim = X_raw.shape[1]

        if self._raw_dim > self.vector_size:
            logger.info(
                "Raw feature dim %d > vector_size %d — fitting PCA.",
                self._raw_dim, self.vector_size,
            )
            self._pca = PCA(n_components=self.vector_size, random_state=42)
            self._pca.fit(X_raw)
        elif self._raw_dim < self.vector_size:
            logger.info(
                "Raw feature dim %d < vector_size %d — zero-padding.",
                self._raw_dim, self.vector_size,
            )
            self._pca = None
        else:
            self._pca = None

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Transform raw DataFrame to (X, y) numpy arrays.

        Args:
            df: Raw DataFrame (target_col is optional for test sets).

        Returns:
            X: float32 array of shape (N, vector_size)
            y: float32 array of shape (N,) — all zeros if target_col absent.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        X_raw = self._pipeline.transform(df).astype(np.float32)

        if self._pca is not None:
            X = self._pca.transform(X_raw).astype(np.float32)
        elif self._raw_dim < self.vector_size:
            pad = np.zeros((len(X_raw), self.vector_size - self._raw_dim), dtype=np.float32)
            X = np.concatenate([X_raw, pad], axis=1)
        else:
            X = X_raw

        if self.target_col in df.columns:
            y = df[self.target_col].values.astype(np.float32)
        else:
            y = np.zeros(len(df), dtype=np.float32)

        return X, y

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Preprocessor saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "StandalonePreprocessor":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Preprocessor loaded from %s", path)
        return obj
