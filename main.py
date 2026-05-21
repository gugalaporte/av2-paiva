"""Orquestrador do experimento de transfer learning."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Garante que a raiz do projeto está no path antes dos imports de src
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.analysis import run_full_analysis
from src.config import CONFIG, CONFIG_JSON, FIGURES_DIR, RESULTS_DIR, RUNS_CSV
from src.experiment import run_all_experiments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def setup_directories(results_dir: Path) -> None:
    """Cria diretórios de resultados e figuras."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)


def save_experiment_config(config: dict, path: Path) -> None:
    """Persiste configuração completa em JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def get_device() -> torch.device:
    """Seleciona CUDA se disponível; caso contrário CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("GPU detectada: %s", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        logger.warning(
            "GPU não disponível. Execução em CPU (estimativa: 6–10 horas para 60 runs)."
        )
    return device


def main() -> None:
    """Executa experimento completo e análise estatística."""
    setup_directories(RESULTS_DIR)
    save_experiment_config(CONFIG, CONFIG_JSON)

    device = get_device()
    logger.info("Iniciando experimento (%d seeds × 2 cenários)...", len(CONFIG["seeds"]))

    try:
        df = run_all_experiments(CONFIG, device, RUNS_CSV)
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    logger.info("Treinamento concluído. %d runs em %s", len(df), RUNS_CSV)

    expected = len(CONFIG["seeds"]) * 2
    if len(df) < expected:
        logger.warning(
            "Runs incompletas (%d/%d). Análise usará dados disponíveis.",
            len(df),
            expected,
        )

    stats = run_full_analysis(df, CONFIG, RESULTS_DIR)

    logger.info("--- Resumo estatístico ---")
    logger.info(
        "H₀: %.4f ± %.4f | H₁: %.4f ± %.4f",
        stats["mean_h0"],
        stats["std_h0"],
        stats["mean_h1"],
        stats["std_h1"],
    )
    logger.info(
        "Diferença média (H₁−H₀): %.4f | IC 95%%: [%.4f, %.4f]",
        stats["mean_diff_h1_minus_h0"],
        stats["ci_95_diff"][0],
        stats["ci_95_diff"][1],
    )
    logger.info("Teste: %s | p-value: %s", stats["test_used"], stats["p_value"])
    logger.info("Cohen's d: %.4f", stats["cohens_d_paired"])
    logger.info("%s", stats["conclusion"])
    logger.info("Figuras salvas em %s", FIGURES_DIR)


if __name__ == "__main__":
    main()
