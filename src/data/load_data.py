import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class DataLoader:
    # Load raw tabular datasets with validation and sanity analysis.

    def __init__(self, data_dir: str = "Sample_datasets"):
        self.data_dir = Path(data_dir)
        self.loaded_data = None
        self.dataset_info = {}

    def load_kaggle_fraud(
        self, filename: str = "credit-card-1/creditcard.csv"
    ) -> pd.DataFrame:
        path = self.data_dir / filename

        logger.info(f"Loading Kaggle fraud dataset from {path}")

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        df = pd.read_csv(path)

        logger.info(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")

        self.loaded_data = df
        self.dataset_info = {
            "source": "kaggle_mlg_ulb",
            "filename": filename,
            "rows": len(df),
            "columns": len(df.columns),
            "column_list": list(df.columns),
        }

        return df

    def load_by_name(self, name: str) -> pd.DataFrame:
        if name.lower() in ["kaggle", "kaggle_fraud", "creditcard"]:
            return self.load_kaggle_fraud()
        else:
            raise ValueError(f"Unknown dataset: {name}. Only Kaggle ULB credit card dataset is supported.")

    def analyze(
        self,
        df: Optional[pd.DataFrame] = None,
        label_col: Optional[str] = None,
        label_positive: int = 1,
    ) -> Dict[str, Any]:
        # Perform sanity analysis on a dataset.
        if df is None:
            df = self.loaded_data
        if df is None:
            return {"error": "No data loaded"}

        analysis: Dict[str, Any] = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "null_counts": df.isnull().sum().to_dict(),
            "memory_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
        }

        # Auto-detect label column if not provided
        if label_col is None:
            for candidate in ["Class", "is_fraud", "label", "target"]:
                if candidate in df.columns:
                    label_col = candidate
                    break

        if label_col and label_col in df.columns:
            pos = (df[label_col] == label_positive).sum()
            neg = len(df) - pos
            analysis["class_distribution"] = {
                "label_column": label_col,
                "total": len(df),
                "positive": int(pos),
                "negative": int(neg),
                "positive_ratio": float(pos / len(df)),
            }
            logger.info(
                "Analysis: %d rows, positive_ratio=%.4f (col='%s')",
                len(df), float(pos / len(df)), label_col,
            )

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            analysis["numeric_summary"] = df[numeric_cols].describe().to_dict()

        return analysis
