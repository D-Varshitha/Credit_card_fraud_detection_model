import sys
import yaml
import torch
import numpy as np
from pathlib import Path

# Add the root directory to path to import src modules
sys.path.append(str(Path(".").resolve()))

from src.fl.client import FederatedClient, create_client_fn
from src.models.Fed_model import create_model

def test():
    print("Loading config...")
    with open("configs/model_config.yaml") as f:
        model_config = yaml.safe_load(f)
    with open("configs/fl_config.yaml") as f:
        fl_config = yaml.safe_load(f)

    artifacts_dir = "artifacts"
    data_dir = "data/splits"

    # Load client A
    print("Building client A...")
    client_ids = ["client_a", "client_b", "client_c"]
    privacy_config = {"enabled": False}
    train_config = {
        "epochs": 1,
        "batch_size": 256,
        "lr": 0.001,
        "mu": 0.0,
        "optimizer": "adamw",
    }

    from src.main.run_fl_simulation import build_client_fn
    client_fn, input_dim = build_client_fn(
        client_ids=client_ids,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        model_config=model_config,
        train_config=train_config,
        privacy_config=privacy_config,
    )

    print("Initializing global model...")
    global_model = create_model(input_dim=input_dim, config=model_config)
    initial_params_np = [p.cpu().numpy() for p in global_model.get_parameters()]
    print(f"Initial global model param 0 shape={initial_params_np[0].shape} mean={initial_params_np[0].mean():.6f}")

    # Fit client 0 (cid "0")
    print("Fitting client 0...")
    client = client_fn("0")
    
    # Check if client model is initialized with non-zero weights
    client_initial_param_0 = client.model.get_parameters()[0].cpu().numpy()
    print(f"Client model initial param 0 mean={client_initial_param_0.mean():.6f} std={client_initial_param_0.std():.6f}")

    updated_params, num_examples, metrics = client.fit(
        initial_params_np,
        {"local_epochs": 1, "lr": 0.001, "mu": 0.0, "round": 1}
    )
    
    w_np = np.array(updated_params[0])
    print(f"Client fit output weight 0 shape={w_np.shape} mean={w_np.mean():.6f} std={w_np.std():.6f}")

if __name__ == "__main__":
    test()
