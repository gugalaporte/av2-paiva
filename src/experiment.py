"""Orquestração das 30 simulações pareadas por cenário."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data import (
    build_dataloaders,
    load_fashion_mnist,
    sample_few_shot_subset,
    set_seed,
    split_train_val,
)
from src.model import ScenarioName, build_resnet18, get_optimizer
from src.train import EpochMetrics, compute_metrics, fit_with_early_stopping

logger = logging.getLogger(__name__)

RUN_COLUMNS = [
    "seed",
    "scenario",
    "test_accuracy",
    "test_f1_macro",
    "train_accuracy",
    "train_time_sec",
    "num_epochs",
    "history_json",
]


@dataclass
class RunResult:
    """Resultado de uma simulação."""

    seed: int
    scenario: str
    test_accuracy: float
    test_f1_macro: float
    train_accuracy: float
    train_time_sec: float
    num_epochs: int
    history: list[EpochMetrics]


def _history_to_json(history: list[EpochMetrics]) -> str:
    """Serializa histórico de épocas para armazenamento no CSV."""
    return json.dumps([asdict(h) for h in history])


def save_partial_result(row: dict[str, Any], csv_path: Path) -> None:
    """Append incremental ao CSV de resultados."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_row = pd.DataFrame([row])
    write_header = not csv_path.exists()
    df_row.to_csv(csv_path, mode="a", header=write_header, index=False)


def _load_completed_keys(csv_path: Path) -> set[tuple[int, str]]:
    """Retorna pares (seed, scenario) já concluídos."""
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return set(zip(df["seed"].astype(int), df["scenario"].astype(str)))


def run_single(
    seed: int,
    scenario: ScenarioName,
    config: dict[str, Any],
    device: torch.device,
    train_full: Dataset,
    test_dataset: Dataset,
    few_shot_subset: Any,
) -> RunResult:
    """Uma simulação: treino com early stopping e métricas finais."""
    set_seed(seed, config)

    train_sub, val_sub = split_train_val(
        few_shot_subset,
        val_fraction=config["val_split"],
        seed=seed,
    )
    train_loader, val_loader, test_loader = build_dataloaders(
        train_sub, val_sub, test_dataset, config
    )

    model = build_resnet18(config["num_classes"], scenario).to(device)
    optimizer = get_optimizer(model, scenario, config)

    model, history, train_time = fit_with_early_stopping(
        model, train_loader, val_loader, optimizer, config, device
    )

    test_acc, test_f1 = compute_metrics(model, test_loader, device)
    train_acc, _ = compute_metrics(model, train_loader, device)

    return RunResult(
        seed=seed,
        scenario=scenario,
        test_accuracy=test_acc,
        test_f1_macro=test_f1,
        train_accuracy=train_acc,
        train_time_sec=train_time,
        num_epochs=len(history),
        history=history,
    )


def run_all_experiments(
    config: dict[str, Any],
    device: torch.device,
    results_path: Path,
) -> pd.DataFrame:
    """Executa 60 runs pareadas; salva runs.csv após cada run."""
    scenarios = config["scenarios"]
    h0_name: ScenarioName = scenarios["H0"]
    h1_name: ScenarioName = scenarios["H1"]
    seeds = config["seeds"]
    total_runs = len(seeds) * 2

    train_full, test_dataset = load_fashion_mnist(config)
    completed = _load_completed_keys(results_path)

    runs_done = len(completed)
    for run_idx, seed in enumerate(seeds):
        few_shot = sample_few_shot_subset(
            train_full,
            seed=seed,
            k_per_class=config["k_shot"],
            num_classes=config["num_classes"],
        )

        for scenario in (h0_name, h1_name):
            if (seed, scenario) in completed:
                logger.info(
                    "Pulando run já concluída — seed=%d, cenário=%s",
                    seed,
                    scenario,
                )
                continue

            runs_done += 1
            label = "H₀" if scenario == h0_name else "H₁"
            logger.info(
                "Run %d/%d — seed=%d — Cenário %s — iniciando...",
                runs_done,
                total_runs,
                seed,
                label,
            )

            result = run_single(
                seed=seed,
                scenario=scenario,
                config=config,
                device=device,
                train_full=train_full,
                test_dataset=test_dataset,
                few_shot_subset=few_shot,
            )

            row = {
                "seed": result.seed,
                "scenario": result.scenario,
                "test_accuracy": result.test_accuracy,
                "test_f1_macro": result.test_f1_macro,
                "train_accuracy": result.train_accuracy,
                "train_time_sec": result.train_time_sec,
                "num_epochs": result.num_epochs,
                "history_json": _history_to_json(result.history),
            }
            save_partial_result(row, results_path)

            logger.info(
                "Run %d — Cenário %s — acc=%.4f — f1=%.4f — tempo=%.1fs",
                run_idx + 1,
                label,
                result.test_accuracy,
                result.test_f1_macro,
                result.train_time_sec,
            )

    if not results_path.exists():
        raise RuntimeError("Nenhuma run foi executada; verifique erros anteriores.")

    return pd.read_csv(results_path)
