"""Optuna tuner entry-point for LiteFraudNet.

Usage (from project root):
    python experiments/kaggle_training/tuning/optuna_tuner.py \\
        --train-config experiments/kaggle_training/configs/train_config.yaml \\
        --tuning-config experiments/kaggle_training/configs/tuning_config.yaml

Outputs:
    experiments/kaggle_training/outputs/optuna_results.json
    experiments/kaggle_training/outputs/best_hparams.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from functools import partial

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

from data.preprocess import StandalonePreprocessor
from data.dataset import load_splits
from tuning.objective import run_trial

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna Hyperparameter Tuning — LiteFraudNet")
    parser.add_argument(
        "--train-config",
        default="experiments/kaggle_training/configs/train_config.yaml",
    )
    parser.add_argument(
        "--tuning-config",
        default="experiments/kaggle_training/configs/tuning_config.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.train_config) as f:
        train_config = yaml.safe_load(f)
    with open(args.tuning_config) as f:
        tuning_config = yaml.safe_load(f)

    # ── Data & Preprocessor ──────────────────────────────────────────────
    ds_cfg = train_config.get("dataset", {})
    train_csv = ds_cfg.get("train_csv", "")
    val_csv = ds_cfg.get("val_csv", "")
    target_col = ds_cfg.get("target_column", "Class")
    val_split = ds_cfg.get("val_split", 0.2)
    seed = ds_cfg.get("random_seed", 42)

    if not Path(train_csv).exists():
        logger.error("Training CSV not found: %s", train_csv)
        sys.exit(1)

    prep_cfg = train_config.get("preprocessing", {})
    preprocessor = StandalonePreprocessor(
        numeric_cols=prep_cfg.get("numeric_cols") or [],
        categorical_cols=prep_cfg.get("categorical_cols") or [],
        target_col=target_col,
        vector_size=prep_cfg.get("vector_size", 64),
        scaler_type=prep_cfg.get("scaler_type", "robust"),
    )
    preprocessor.fit(pd.read_csv(train_csv))

    train_loader, val_loader = load_splits(
        train_csv=train_csv,
        preprocessor=preprocessor,
        val_csv=val_csv if val_csv else None,
        val_split=val_split,
        batch_size=256,   # fixed for data loading; trial controls its own batch_size
        random_seed=seed,
    )

    input_dim = prep_cfg.get("vector_size", 64)

    # ── Optuna Study ─────────────────────────────────────────────────────
    opt_cfg = tuning_config.get("optuna", {})
    n_trials = opt_cfg.get("n_trials", 50)
    storage = opt_cfg.get("storage", None)
    study_name = opt_cfg.get("study_name", "litefraudnet_tuning")

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=TPESampler(seed=seed),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        storage=storage,
        load_if_exists=True,
    )

    objective = partial(
        run_trial,
        train_loader=train_loader,
        val_loader=val_loader,
        input_dim=input_dim,
        tuning_config=tuning_config,
        train_config=train_config,
    )

    logger.info("Starting Optuna study: %d trials", n_trials)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # ── Results ──────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("TUNING COMPLETE")
    logger.info("Best PR-AUC: %.4f  (Trial #%d)", study.best_value, study.best_trial.number)
    logger.info("Best params:")
    for k, v in study.best_params.items():
        logger.info("  %-20s %s", k, v)
    logger.info("=" * 55)

    outputs_cfg = tuning_config.get("outputs", {})
    out_dir = Path(train_config.get("outputs", {}).get("dir", "experiments/kaggle_training/outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save best params
    best_params_path = out_dir / "best_hparams.json"
    with open(best_params_path, "w") as f:
        json.dump(study.best_params, f, indent=4)
    logger.info("Best params saved: %s", best_params_path)

    # Save full trial history
    results = [
        {
            "trial": t.number,
            "value": t.value,
            "params": t.params,
            "state": str(t.state),
        }
        for t in study.trials
    ]
    results_path = out_dir / "optuna_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Full trial history saved: %s", results_path)


if __name__ == "__main__":
    main()
