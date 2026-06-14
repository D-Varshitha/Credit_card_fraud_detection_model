# Hyperparameter Tuning Guide for Federated Learning Model

This guide explains how to perform hyperparameter tuning of the `LiteFraudNet` model under the Federated Learning loop using **Optuna**.

The code is located in:
* `experiments/hparam_tuning/tune_fl.py`

---

## What the Script Does

To perform tuning quickly and safely:
1. **Loads splits into memory:** Reads and pre-processes training and validation splits for all clients (`client_a`, `client_b`, `client_c`) and the global test dataset.
2. **In-Memory Federated Simulation:** Runs a federated learning loop *entirely in-memory* (without starting Flower's heavy gRPC/Ray multiprocessing framework). This allows each Optuna trial to execute in a few seconds.
3. **Hyperparameter Search Space:**
   * `lr` (learning rate): Log-uniform range `[1e-4, 1e-2]`
   * `fedprox_mu` (FedProx regularization): Log-uniform range `[1e-4, 1.0]`
   * `batch_size`: Categorical choice of `[128, 256, 512]`
   * `local_epochs`: Integer range `[1, 5]`
   * `dropout`: Uniform range `[0.0, 0.5]`
4. **Optimization Target:** Evaluates the global aggregated model weights on the holdout test set after 3 rounds, maximizing the **Precision-Recall Area Under the Curve (PR-AUC)**.
5. **Output:** Saves the optimal configuration as a JSON file at `experiments/hparam_tuning/best_hparams.json`.

---

## How to Run the Tuning Script

### Step 1: Install Optuna
First, ensure that `optuna` is installed in your python environment:
```bash
pip install optuna
```

### Step 2: Execute the Script
Run the script from the root workspace directory:
```bash
python experiments/hparam_tuning/tune_fl.py
```

---

## Applying the Best Parameters
Once tuning completes, the best parameters will be written to `experiments/hparam_tuning/best_hparams.json`. You can copy these parameters into your active configurations:
1. Local model configuration defaults: `configs/model_config.yaml`
2. Federated Learning communication defaults: `configs/fl_config.yaml`
