"""Search space definition for Optuna tuning.

Edit this file to change what hyperparameters Optuna explores
and what ranges / choices are available.
"""

from typing import Any, Dict
import optuna


def suggest_hyperparameters(trial: optuna.Trial, tuning_config: Dict[str, Any]) -> Dict[str, Any]:
    """Sample a hyperparameter configuration for one Optuna trial.

    Reads ranges from tuning_config["search_space"] so they can be
    adjusted via tuning_config.yaml without touching Python code.

    Args:
        trial:         Optuna trial object.
        tuning_config: Loaded tuning_config.yaml dict.

    Returns:
        Dictionary of suggested hyperparameter values.
    """
    ss = tuning_config.get("search_space", {})

    def _float(name: str, default_low: float, default_high: float, log: bool = False) -> float:
        cfg = ss.get(name, {})
        return trial.suggest_float(
            name,
            cfg.get("low", default_low),
            cfg.get("high", default_high),
            log=cfg.get("log", log),
        )

    def _int(name: str, default_low: int, default_high: int) -> int:
        cfg = ss.get(name, {})
        return trial.suggest_int(name, cfg.get("low", default_low), cfg.get("high", default_high))

    def _categorical(name: str, default_choices: list) -> Any:
        cfg = ss.get(name, {})
        return trial.suggest_categorical(name, cfg.get("choices", default_choices))

    return {
        "learning_rate":  _float("learning_rate", 1e-4, 1e-2, log=True),
        "weight_decay":   _float("weight_decay",  1e-5, 1e-2, log=True),
        "batch_size":     _categorical("batch_size", [64, 128, 256]),
        "dropout":        _float("dropout", 0.0, 0.5),
        "hidden_dim":     _categorical("hidden_dim", [32, 64, 128]),
        "embedding_dim":  _categorical("embedding_dim", [16, 32, 64]),
        "local_epochs":   _int("local_epochs", 1, 15),
        "proximal_mu":    _float("proximal_mu", 1e-4, 1.0, log=True),
    }
