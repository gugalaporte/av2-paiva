"""Configuração centralizada do experimento."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Diretórios do projeto (relativos à raiz onde main.py é executado)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
RUNS_CSV = RESULTS_DIR / "runs.csv"
STATS_JSON = RESULTS_DIR / "stats.json"
CONFIG_JSON = RESULTS_DIR / "config.json"

CONFIG: dict[str, Any] = {
    # Experimental design
    "seeds": list(range(42, 72)),
    "k_shot": 10,
    "num_classes": 10,
    "scenarios": {
        "H0": "H0_feature_extraction",
        "H1": "H1_fine_tuning",
    },
    # Data
    "image_size": 224,
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],
    "val_split": 0.2,
    # Training
    "batch_size": 32,
    "epochs": 30,
    "early_stopping_patience": 5,
    "lr_fc": 1e-3,
    "lr_layer4": 1e-4,
    "optimizer": "adam",
    "loss": "cross_entropy",
    # Statistics
    "alpha": 0.05,
    "confidence_level": 0.95,
    # Output
    "figure_dpi": 300,
    "figure_facecolor": "white",
    # Reproducibility
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    # DataLoader
    "num_workers": 0,
    "pin_memory": True,
}
