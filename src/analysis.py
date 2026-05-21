"""Testes estatísticos e geração de figuras."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.train import EpochMetrics

logger = logging.getLogger(__name__)


def _parse_histories(df: pd.DataFrame, scenario: str) -> list[list[EpochMetrics]]:
    """Reconstrói listas de EpochMetrics a partir do CSV."""
    histories: list[list[EpochMetrics]] = []
    subset = df[df["scenario"] == scenario]
    for _, row in subset.iterrows():
        raw = json.loads(row["history_json"])
        histories.append(
            [
                EpochMetrics(
                    train_loss=h["train_loss"],
                    val_loss=h["val_loss"],
                    train_acc=h["train_acc"],
                    val_acc=h["val_acc"],
                )
                for h in raw
            ]
        )
    return histories


def paired_differences(df: pd.DataFrame, h0: str, h1: str) -> np.ndarray:
    """Retorna acc_H1 - acc_H0 por seed (experimento pareado)."""
    h0_df = df[df["scenario"] == h0].set_index("seed")["test_accuracy"]
    h1_df = df[df["scenario"] == h1].set_index("seed")["test_accuracy"]
    aligned = pd.concat([h0_df, h1_df], axis=1, keys=["h0", "h1"]).dropna()
    return (aligned["h1"] - aligned["h0"]).values


def _cohens_d_paired(diffs: np.ndarray) -> float:
    """Tamanho de efeito Cohen's d para amostras pareadas."""
    if len(diffs) < 2:
        return float("nan")
    return float(np.mean(diffs) / np.std(diffs, ddof=1))


def _ci_95(diffs: np.ndarray, confidence: float) -> tuple[float, float]:
    """Intervalo de confiança da média das diferenças (distribuição t)."""
    n = len(diffs)
    mean = np.mean(diffs)
    se = stats.sem(diffs)
    t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)
    margin = t_crit * se
    return float(mean - margin), float(mean + margin)


def run_statistical_tests(
    diffs: np.ndarray,
    acc_h0: np.ndarray,
    acc_h1: np.ndarray,
    alpha: float,
    confidence: float,
) -> dict[str, Any]:
    """
    Shapiro-Wilk nas diferenças pareadas.

    Se p > alpha → t-test pareado bicaudal; senão → Wilcoxon.
    """
    shapiro_stat, p_shapiro = stats.shapiro(diffs)

    if p_shapiro > alpha:
        test_name = "paired_t_test"
        test_stat, p_value = stats.ttest_rel(acc_h1, acc_h0)
        effect_size = _cohens_d_paired(diffs)
    else:
        test_name = "wilcoxon_signed_rank"
        try:
            test_stat, p_value = stats.wilcoxon(acc_h1, acc_h0, alternative="two-sided")
        except ValueError:
            test_stat, p_value = float("nan"), float("nan")
        effect_size = _cohens_d_paired(diffs)

    ci_low, ci_high = _ci_95(diffs, confidence)
    mean_diff = float(np.mean(diffs))

    reject_null = bool(p_value < alpha) if not np.isnan(p_value) else False
    conclusion = (
        "Rejeita-se H₀ (diferença estatisticamente significativa entre cenários) "
        f"ao nível α={alpha}."
        if reject_null
        else f"Não se rejeita H₀ ao nível α={alpha} (sem evidência suficiente de diferença)."
    )

    return {
        "n_pairs": int(len(diffs)),
        "mean_h0": float(np.mean(acc_h0)),
        "std_h0": float(np.std(acc_h0, ddof=1)),
        "mean_h1": float(np.mean(acc_h1)),
        "std_h1": float(np.std(acc_h1, ddof=1)),
        "mean_diff_h1_minus_h0": mean_diff,
        "std_diff": float(np.std(diffs, ddof=1)),
        "ci_95_diff": [ci_low, ci_high],
        "shapiro_w": float(shapiro_stat),
        "p_shapiro": float(p_shapiro),
        "test_used": test_name,
        "test_statistic": float(test_stat) if not np.isnan(test_stat) else None,
        "p_value": float(p_value) if not np.isnan(p_value) else None,
        "cohens_d_paired": effect_size,
        "alpha": alpha,
        "reject_null": reject_null,
        "conclusion": conclusion,
    }


def plot_boxplot_comparison(
    df: pd.DataFrame,
    h0: str,
    h1: str,
    out_path: Path,
    dpi: int,
    facecolor: str,
) -> None:
    """Boxplot comparativo das acurácias de teste."""
    plot_df = df[df["scenario"].isin([h0, h1])].copy()
    plot_df["cenário"] = plot_df["scenario"].map({h0: "H₀ (Feature Extraction)", h1: "H₁ (Fine-tuning)"})

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=facecolor)
    sns.boxplot(data=plot_df, x="cenário", y="test_accuracy", ax=ax, palette="Set2")
    sns.stripplot(data=plot_df, x="cenário", y="test_accuracy", ax=ax, color="0.3", alpha=0.5, size=4)
    ax.set_ylabel("Acurácia no test set")
    ax.set_xlabel("")
    ax.set_title("Comparação de acurácias — 30 runs pareadas")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor=facecolor, bbox_inches="tight")
    plt.close(fig)


def plot_diff_histogram(
    diffs: np.ndarray,
    out_path: Path,
    dpi: int,
    facecolor: str,
) -> None:
    """Histograma + KDE das diferenças pareadas (H₁ − H₀)."""
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=facecolor)
    sns.histplot(diffs, kde=True, ax=ax, color="steelblue", edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero")
    ax.axvline(np.mean(diffs), color="green", linestyle="-", linewidth=1.5, label=f"Média={np.mean(diffs):.4f}")
    ax.set_xlabel("Diferença de acurácia (H₁ − H₀)")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição das diferenças pareadas")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor=facecolor, bbox_inches="tight")
    plt.close(fig)


def _align_epoch_metrics(
    histories: list[list[EpochMetrics]],
) -> dict[str, np.ndarray]:
    """Alinha épocas e calcula média e IC 95% por métrica."""
    max_epochs = max(len(h) for h in histories)
    metrics = ["train_loss", "val_loss", "train_acc", "val_acc"]
    result: dict[str, np.ndarray] = {}

    for metric in metrics:
        matrix = np.full((len(histories), max_epochs), np.nan)
        for i, hist in enumerate(histories):
            for j, epoch in enumerate(hist):
                matrix[i, j] = getattr(epoch, metric)

        mean = np.nanmean(matrix, axis=0)
        n_valid = np.sum(~np.isnan(matrix), axis=0)
        std = np.nanstd(matrix, axis=0, ddof=1)
        se = std / np.sqrt(np.maximum(n_valid, 1))
        t_crit = stats.t.ppf(0.975, np.maximum(n_valid - 1, 1))
        ci_low = mean - t_crit * se
        ci_high = mean + t_crit * se
        result[f"{metric}_mean"] = mean
        result[f"{metric}_ci_low"] = ci_low
        result[f"{metric}_ci_high"] = ci_high

    result["epochs"] = np.arange(1, max_epochs + 1)
    return result


def plot_learning_curves(
    histories: list[list[EpochMetrics]],
    scenario_label: str,
    out_path: Path,
    dpi: int,
    facecolor: str,
) -> None:
    """Curvas de aprendizado médias com IC 95% sombreado."""
    aligned = _align_epoch_metrics(histories)
    epochs = aligned["epochs"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=facecolor)
    panels = [
        (axes[0, 0], "train_loss", "Train Loss"),
        (axes[0, 1], "val_loss", "Val Loss"),
        (axes[1, 0], "train_acc", "Train Acc"),
        (axes[1, 1], "val_acc", "Val Acc"),
    ]

    for ax, metric, title in panels:
        mean = aligned[f"{metric}_mean"]
        low = aligned[f"{metric}_ci_low"]
        high = aligned[f"{metric}_ci_high"]
        ax.plot(epochs, mean, color="steelblue", linewidth=2)
        ax.fill_between(epochs, low, high, alpha=0.25, color="steelblue")
        ax.set_xlabel("Época")
        ax.set_ylabel(title.split()[-1])
        ax.set_title(f"{title} (média ± IC 95%)")

    fig.suptitle(f"Curvas de aprendizado — {scenario_label}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor=facecolor, bbox_inches="tight")
    plt.close(fig)


def plot_paired_scatter(
    df: pd.DataFrame,
    h0: str,
    h1: str,
    out_path: Path,
    dpi: int,
    facecolor: str,
) -> None:
    """Scatter pareado com linha y=x."""
    h0_df = df[df["scenario"] == h0].set_index("seed")["test_accuracy"]
    h1_df = df[df["scenario"] == h1].set_index("seed")["test_accuracy"]
    aligned = pd.concat([h0_df, h1_df], axis=1, keys=["h0", "h1"]).dropna()

    fig, ax = plt.subplots(figsize=(7, 7), facecolor=facecolor)
    ax.scatter(aligned["h0"], aligned["h1"], alpha=0.7, edgecolors="k", linewidths=0.5)
    lims = [
        min(aligned["h0"].min(), aligned["h1"].min()) - 0.02,
        max(aligned["h0"].max(), aligned["h1"].max()) + 0.02,
    ]
    ax.plot(lims, lims, "r--", label="y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Acurácia H₀ (Feature Extraction)")
    ax.set_ylabel("Acurácia H₁ (Fine-tuning)")
    ax.set_title("Scatter plot pareado — acurácia por seed")
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor=facecolor, bbox_inches="tight")
    plt.close(fig)


def plot_train_test_gap(
    df: pd.DataFrame,
    h0: str,
    h1: str,
    out_path: Path,
    dpi: int,
    facecolor: str,
) -> None:
    """Bar plot do gap treino-teste médio por cenário."""
    plot_df = df[df["scenario"].isin([h0, h1])].copy()
    plot_df["gap"] = plot_df["train_accuracy"] - plot_df["test_accuracy"]
    plot_df["cenário"] = plot_df["scenario"].map({h0: "H₀", h1: "H₁"})

    summary = plot_df.groupby("cenário")["gap"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=facecolor)
    ax.bar(
        summary["cenário"],
        summary["mean"],
        yerr=summary["std"],
        capsize=6,
        color=["#66c2a5", "#fc8d62"],
        edgecolor="black",
    )
    ax.set_ylabel("Gap treino − teste (acurácia)")
    ax.set_xlabel("Cenário")
    ax.set_title("Overfitting: gap médio treino-teste")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor=facecolor, bbox_inches="tight")
    plt.close(fig)


def run_full_analysis(
    df: pd.DataFrame,
    config: dict[str, Any],
    results_dir: Path,
) -> dict[str, Any]:
    """Gera stats.json e 5 figuras PNG."""
    scenarios = config["scenarios"]
    h0 = scenarios["H0"]
    h1 = scenarios["H1"]
    alpha = config["alpha"]
    confidence = config["confidence_level"]
    dpi = config["figure_dpi"]
    facecolor = config["figure_facecolor"]

    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    diffs = paired_differences(df, h0, h1)
    h1_seeds = df[df["scenario"] == h1]["seed"].values
    acc_h0 = df[df["scenario"] == h0].set_index("seed").loc[h1_seeds]["test_accuracy"].values
    acc_h1 = df[df["scenario"] == h1].set_index("seed").loc[h1_seeds]["test_accuracy"].values

    stats_result = run_statistical_tests(diffs, acc_h0, acc_h1, alpha, confidence)

    plot_boxplot_comparison(df, h0, h1, figures_dir / "01_boxplot_accuracy.png", dpi, facecolor)
    plot_diff_histogram(diffs, figures_dir / "02_histogram_differences.png", dpi, facecolor)

    histories_h0 = _parse_histories(df, h0)
    histories_h1 = _parse_histories(df, h1)
    plot_learning_curves(
        histories_h0, "H₀ (Feature Extraction)", figures_dir / "03a_learning_curves_H0.png", dpi, facecolor
    )
    plot_learning_curves(
        histories_h1, "H₁ (Fine-tuning)", figures_dir / "03b_learning_curves_H1.png", dpi, facecolor
    )

    plot_paired_scatter(df, h0, h1, figures_dir / "04_scatter_paired.png", dpi, facecolor)
    plot_train_test_gap(df, h0, h1, figures_dir / "05_train_test_gap.png", dpi, facecolor)

    stats_path = results_dir / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_result, f, indent=2, ensure_ascii=False)

    logger.info("Análise concluída. Resultados em %s", stats_path)
    logger.info("Conclusão: %s", stats_result["conclusion"])

    return stats_result
