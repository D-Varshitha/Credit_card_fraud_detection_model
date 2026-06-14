import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# Add the root directory to path to import src modules
sys.path.append(str(Path(".").resolve()))

from src.prediction.predictor import GlobalModelPredictor

def test_final_model():
    print("Initializing predictor...")
    predictor = GlobalModelPredictor.from_artifacts("artifacts")
    print("Predictor loaded successfully.")
    print("Summary:", predictor.get_summary())

    # Check a few model weights to verify they are non-zero
    for k, v in list(predictor.model.state_dict().items())[:3]:
        print(f"  {k} mean={v.mean().item():.6f} std={v.std().item():.6f}")

    # Create dummy rows with different features
    rows = []
    for val, amt in [(-0.5, 10.0), (1.5, 1000.0), (-3.0, 50.0)]:
        row = {"Time": 0, "Class": 0}
        for i in range(1, 29):
            row[f"V{i}"] = val
        row["Amount"] = amt
        rows.append(row)

    df = pd.DataFrame(rows)
    scored_df = predictor.predict(df)
    print("\n--- Predictions with FINAL_global_model.pt ---")
    print(scored_df[["Amount", "fraud_risk_score"]])

if __name__ == "__main__":
    test_final_model()
