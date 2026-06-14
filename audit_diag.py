"""Audit diagnostic — run from project root."""
import sys, torch, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, '.')

from src.prediction.predictor import GlobalModelPredictor

pred = GlobalModelPredictor.from_artifacts('artifacts')
print("Threshold:", pred.threshold)
print("Input dim:", pred.input_dim)

# ── Test 1: scan.py-style rows (V1-V28=0, Amount varies) ─────────────────────
print("\n--- TEST 1: scan.py rows (V1-V28=0.0, Amount varies) ---")
rows_scan = []
for amt in [0, 1, 99.99, 500, 3500]:
    r = {f"V{i}": 0.0 for i in range(1, 29)}
    r["Time"] = 0
    r["Amount"] = amt
    r["Class"] = 0
    rows_scan.append(r)
df_scan = pd.DataFrame(rows_scan)
result = pred.predict(df_scan)
for i, score in enumerate(result["fraud_risk_score"].values):
    amt = rows_scan[i]["Amount"]
    print(f"  Amount={amt:>8.2f}  ->  score={score:.6f}")

# ── Test 2: real feature rows ─────────────────────────────────────────────────
print("\n--- TEST 2: Real rows from global_test.csv ---")
test_df = pd.read_csv("data/splits/global_test.csv").head(5)
result2 = pred.predict(test_df)
for i in range(len(result2)):
    score = result2["fraud_risk_score"].iloc[i]
    amt = test_df["Amount"].iloc[i]
    label = int(test_df["Class"].iloc[i])
    print(f"  Row {i+1}  Amount={amt:>8.2f}  Class={label}  ->  score={score:.6f}")

# ── Test 3: squeeze() shape on 1-row vs 5-row tensor ─────────────────────────
print("\n--- TEST 3: squeeze() shape ---")
t1 = torch.tensor([[0.123]])
print(f"  1-row tensor shape before squeeze: {t1.shape}")
print(f"  1-row tensor shape after  squeeze: {t1.squeeze().shape}")
t5 = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.5]])
print(f"  5-row tensor shape before squeeze: {t5.shape}")
print(f"  5-row tensor shape after  squeeze: {t5.squeeze().shape}")
