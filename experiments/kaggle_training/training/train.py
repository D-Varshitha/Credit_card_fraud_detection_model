"""Entry-point script for standalone LiteFraudNet training.

Usage (from project root):
    python experiments/kaggle_training/training/train.py \\
        --config experiments/kaggle_training/configs/train_config.yaml

The script:
    1. Loads the YAML config
    2. Fits the preprocessor on the training CSV
    3. Builds the DataLoaders
    4. Creates LiteFraudNet
    5. Runs the Trainer
    6. Saves best + last checkpoints and training_metrics.json
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

# Make the workspace importable without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.preprocess import StandalonePreprocessor
from data.dataset import load_splits
from model.litefraudnet import build_model
from training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LiteFraudNet")
    parser.add_argument(
        "--config",
        default="experiments/kaggle_training/configs/train_config.yaml",
        help="Path to train_config.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config not found: %s", config_path)
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # ── Dataset ─────────────────────────────────────────────────────────
    ds_cfg = config.get("dataset", {})
    train_csv = ds_cfg.get("train_csv", "")
    val_csv = ds_cfg.get("val_csv", "")
    target_col = ds_cfg.get("target_column", "Class")
    val_split = ds_cfg.get("val_split", 0.2)
    seed = ds_cfg.get("random_seed", 42)

    if not Path(train_csv).exists():
        logger.error("Training CSV not found: %s", train_csv)
        sys.exit(1)

    # ── Preprocessing ────────────────────────────────────────────────────
    prep_cfg = config.get("preprocessing", {})
    preprocessor = StandalonePreprocessor(
        numeric_cols=prep_cfg.get("numeric_cols") or [],
        categorical_cols=prep_cfg.get("categorical_cols") or [],
        target_col=target_col,
        vector_size=prep_cfg.get("vector_size", 64),
        scaler_type=prep_cfg.get("scaler_type", "robust"),
    )

    df_train = pd.read_csv(train_csv)
    preprocessor.fit(df_train)

    # Save fitted preprocessor
    ckpt_dir = config.get("checkpoints", {}).get("dir", "experiments/kaggle_training/checkpoints")
    preprocessor.save(str(Path(ckpt_dir) / "preprocessor.pkl"))

    train_loader, val_loader = load_splits(
        train_csv=train_csv,
        preprocessor=preprocessor,
        val_csv=val_csv if val_csv else None,
        val_split=val_split,
        batch_size=config.get("training", {}).get("batch_size", 256),
        random_seed=seed,
    )

    # ── Model ────────────────────────────────────────────────────────────
    model_cfg = config.get("model", {})
    # Ensure input_dim matches preprocessor output
    model_cfg["input_dim"] = prep_cfg.get("vector_size", 64)
    model = build_model({"model": model_cfg})
    logger.info("Model: %s", model)

    # ── Training ─────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        config=config,
        checkpoint_dir=ckpt_dir,
        outputs_dir=config.get("outputs", {}).get("dir", "experiments/kaggle_training/outputs"),
    )

    best_metrics = trainer.fit(train_loader, val_loader)

    logger.info("Final best metrics:")
    for k, v in best_metrics.items():
        logger.info("  %s: %.4f", k, v)


if __name__ == "__main__":
    main()
