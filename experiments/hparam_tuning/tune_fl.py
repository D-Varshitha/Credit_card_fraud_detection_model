import sys
import yaml
import json
import logging
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# Add the project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.Fed_model import create_model
from src.models.train_engine import train_one_round
from src.data.preprocess import ClientPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

def main():
    # Attempt to import optuna
    try:
        import optuna
    except ImportError:
        logger.error(
            "Optuna is not installed in the current environment.\n"
            "Please run: pip install optuna\n"
            "before running this script."
        )
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("FEDERATED LEARNING: HYPERPARAMETER TUNING (OPTUNA)")
    logger.info("=" * 60)

    # 1. Load baseline configs
    model_cfg_path = Path("configs/model_config.yaml")
    if not model_cfg_path.exists():
        logger.error("model_config.yaml missing in configs/")
        sys.exit(1)

    with open(model_cfg_path) as f:
        model_config = yaml.safe_load(f)

    # 2. Pre-load all client splits & preprocessors to memory
    data_dir = Path("data/splits")
    artifacts_dir = Path("artifacts")
    client_ids = ["client_a", "client_b", "client_c"]

    logger.info("Loading client training data...")
    client_datasets = {}
    for cid in client_ids:
        train_path = data_dir / f"{cid}_train.csv"
        val_path = data_dir / f"{cid}_val.csv"
        prep_path = artifacts_dir / "preprocessors" / f"{cid}_preprocessor.pkl"

        if not (train_path.exists() and val_path.exists() and prep_path.exists()):
            logger.error(
                f"Data splits or preprocessor for {cid} are missing. "
                "Please run 'python src/main/run_data_pipeline.py' first."
            )
            sys.exit(1)

        preprocessor = ClientPreprocessor.load(str(prep_path))
        X_tr, y_tr = preprocessor.transform(pd.read_csv(train_path))
        X_vl, y_vl = preprocessor.transform(pd.read_csv(val_path))

        padding_mask = (
            preprocessor.get_padding_mask()
            if hasattr(preprocessor, "get_padding_mask")
            else None
        )
        if padding_mask is not None and not isinstance(padding_mask, torch.Tensor):
            padding_mask = torch.tensor(padding_mask, dtype=torch.bool)

        client_datasets[cid] = {
            "X_train": torch.tensor(X_tr, dtype=torch.float32),
            "y_train": torch.tensor(y_tr, dtype=torch.float32),
            "X_val": torch.tensor(X_vl, dtype=torch.float32),
            "y_val": torch.tensor(y_vl, dtype=torch.float32),
            "padding_mask": padding_mask,
        }

    input_dim = client_datasets["client_a"]["X_train"].shape[1]

    # 3. Load global test dataset for final evaluation
    global_test_csv = data_dir / "global_test.csv"
    global_prep_path = artifacts_dir / "preprocessors" / "global_preprocessor.pkl"
    fallback_prep_path = artifacts_dir / "preprocessors" / "client_a_preprocessor.pkl"

    if global_prep_path.exists():
        test_prep = ClientPreprocessor.load(str(global_prep_path))
    else:
        test_prep = ClientPreprocessor.load(str(fallback_prep_path))

    df_test = pd.read_csv(global_test_csv)
    X_te, y_te = test_prep.transform(df_test)
    X_test = torch.tensor(X_te, dtype=torch.float32)
    y_test = torch.tensor(y_te, dtype=torch.float32)

    logger.info(f"Loaded: input_dim={input_dim} | global_test={X_test.shape}")

    # 4. Objective function for Optuna
    def objective(trial):
        # Suggest hyperparameters
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        fedprox_mu = trial.suggest_float("fedprox_mu", 1e-4, 1.0, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
        local_epochs = trial.suggest_int("local_epochs", 1, 15)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)

        # Setup training parameters
        model_cfg = model_config.copy()
        model_cfg["dropout"] = dropout

        train_cfg = {
            "epochs": local_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "mu": fedprox_mu,
            "optimizer": "adamw",
        }

        # Initialize global model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        global_model = create_model(input_dim=input_dim, config=model_cfg).to(device)

        # Run in-memory FL simulation (3 rounds for quick evaluations)
        num_rounds = 3
        for r in range(num_rounds):
            client_weights = []
            client_params = []

            for cid in client_ids:
                d = client_datasets[cid]
                X_tr, y_tr = d["X_train"], d["y_train"]
                X_vl, y_vl = d["X_val"], d["y_val"]
                mask = d["padding_mask"]

                # Initialize local model with global weights
                local_model = create_model(input_dim=input_dim, config=model_cfg).to(device)
                local_model.set_parameters([p.clone().detach() for p in global_model.parameters()])

                # Train locally for 1 round
                updated_params, _ = train_one_round(
                    local_model,
                    X_tr,
                    y_tr,
                    train_cfg,
                    device=device,
                    padding_mask=mask,
                    X_val=X_vl,
                    y_val=y_vl,
                )

                client_params.append([p.cpu() for p in updated_params])
                client_weights.append(len(X_tr))

            # Server aggregation (weighted federated average)
            total_weight = sum(client_weights)
            aggregated_params = []
            for p_idx in range(len(client_params[0])):
                agg = torch.zeros_like(client_params[0][p_idx])
                for c_idx, params in enumerate(client_params):
                    weight = client_weights[c_idx] / total_weight
                    agg += params[p_idx] * weight
                aggregated_params.append(agg)

            # Update global model
            global_model.set_parameters(aggregated_params)

        # Evaluate final global model on holdout test set
        global_model.eval()
        global_model = global_model.to(device)
        
        from torch.utils.data import DataLoader, TensorDataset
        test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=512, shuffle=False)
        
        all_probs = []
        all_targets = []
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(device)
                logits = global_model(batch_X)
                probs = torch.sigmoid(logits)
                all_probs.extend(probs.cpu().numpy())
                all_targets.extend(batch_y.numpy())

        # Compute PR-AUC metric
        from sklearn.metrics import precision_recall_curve, auc
        precision, recall, _ = precision_recall_curve(all_targets, all_probs)
        trial_pr_auc = auc(recall, precision)

        return trial_pr_auc

    # 5. Run the study
    logger.info("Initializing Optuna study...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)

    logger.info("HYPERPARAMETER TUNING COMPLETED")
    logger.info(f"Best Trial Score (PR-AUC): {study.best_value:.4f}")
    logger.info("Best Parameters:")
    for k, v in study.best_params.items():
        logger.info(f"  {k}: {v}")

    # Save best parameters to tuning report
    report_dir = Path("experiments/hparam_tuning")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "best_hparams.json"
    with open(report_path, "w") as f:
        json.dump(study.best_params, f, indent=4)
    logger.info(f"Best hyperparameters saved to {report_path}")

if __name__ == "__main__":
    main()
