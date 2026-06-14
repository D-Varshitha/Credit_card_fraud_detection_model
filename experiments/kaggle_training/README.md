# LiteFraudNet — Kaggle Training Workspace

Isolated R&D environment for training and tuning LiteFraudNet.
**Zero impact on the production FL + KG pipeline.**

---

## Folder Structure

```
experiments/kaggle_training/
├── configs/
│   ├── train_config.yaml       ← training hyperparameters
│   └── tuning_config.yaml      ← Optuna search space & settings
│
├── data/
│   ├── preprocess.py           ← standalone preprocessing pipeline
│   └── dataset.py              ← PyTorch Dataset + DataLoader helpers
│
├── model/
│   ├── litefraudnet.py         ← full LiteFraudNet (self-contained copy)
│   └── residual_block.py       ← ResidualBlock used by LiteFraudNet
│
├── training/
│   ├── train.py                ← main training entry-point (CLI)
│   ├── trainer.py              ← Trainer class (GPU/AMP/early stopping)
│   ├── metrics.py              ← accuracy, precision, recall, F1, ROC-AUC, PR-AUC
│   └── losses.py               ← BCE + FocalLoss
│
├── tuning/
│   ├── optuna_tuner.py         ← Optuna study entry-point (CLI)
│   ├── objective.py            ← per-trial training + evaluation
│   └── search_space.py         ← hyperparameter sampling from YAML config
│
├── checkpoints/                ← best_model.pt, last_model.pt, preprocessor.pkl
├── outputs/                    ← training_metrics.json, optuna_results.json, best_hparams.json
├── notebooks/
│   └── kaggle_training.ipynb   ← run directly on Kaggle GPU
└── README.md
```

---

## Quick Start — Local

```bash
# 1. Install dependencies
pip install torch scikit-learn pandas pyyaml optuna

# 2. Edit the dataset path in configs/train_config.yaml
#    dataset.train_csv: "path/to/creditcard.csv"

# 3. Train
python experiments/kaggle_training/training/train.py \
    --config experiments/kaggle_training/configs/train_config.yaml

# 4. Tune
python experiments/kaggle_training/tuning/optuna_tuner.py \
    --train-config experiments/kaggle_training/configs/train_config.yaml \
    --tuning-config experiments/kaggle_training/configs/tuning_config.yaml
```

---

## Quick Start — Kaggle

1. Upload this folder to your Kaggle notebook as an attached dataset or paste into the working directory.
2. Open `notebooks/kaggle_training.ipynb`.
3. Add the **Credit Card Fraud Detection** dataset from Kaggle (`/kaggle/input/creditcardfraud/creditcard.csv`).
4. Select **GPU accelerator** (T4 / P100 / V100).
5. Run all cells.

---

## GPU Support

The code auto-detects the available device:

| Environment | Device |
|---|---|
| Kaggle T4 / P100 / V100 | `cuda` |
| Local machine with CUDA | `cuda` |
| CPU-only machine | `cpu` |

Mixed Precision Training (AMP) is **automatically enabled on GPU** and skipped on CPU.

---

## Outputs

| File | Description |
|---|---|
| `checkpoints/best_model.pt` | Weights at best val PR-AUC |
| `checkpoints/last_model.pt` | Weights at last epoch |
| `checkpoints/preprocessor.pkl` | Fitted preprocessor |
| `outputs/training_metrics.json` | Per-epoch metrics history |
| `outputs/best_hparams.json` | Optimal hyperparameters from Optuna |
| `outputs/optuna_results.json` | Full trial history |

---

## Applying Best Parameters to Production

After tuning, copy the best values from `outputs/best_hparams.json` into:
- `configs/fl_config.yaml` (for `lr`, `fedprox_mu`, `local_epochs`, `batch_size`)
- `configs/model_config.yaml` (for `dropout`, `hidden_dim`, `embedding_dim`)
