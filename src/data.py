"""Carregamento do Fashion-MNIST e amostragem few-shot."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.datasets import FashionMNIST

logger = logging.getLogger(__name__)


def set_seed(seed: int, config: dict[str, Any] | None = None) -> None:
    """Define seeds em random, numpy e torch (+ cudnn determinístico)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if config is not None:
        torch.backends.cudnn.deterministic = config.get("cudnn_deterministic", True)
        torch.backends.cudnn.benchmark = config.get("cudnn_benchmark", False)


def get_transforms(config: dict[str, Any]) -> transforms.Compose:
    """Resize 224, grayscale→RGB, normalização ImageNet."""
    size = config["image_size"]
    mean = config["imagenet_mean"]
    std = config["imagenet_std"]

    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_fashion_mnist(
    config: dict[str, Any],
    root: str | Path | None = None,
) -> tuple[FashionMNIST, FashionMNIST]:
    """Baixa/carrega train e test sets oficiais do Fashion-MNIST."""
    if root is None:
        root = Path(__file__).resolve().parent.parent / "data"
    root = Path(root)
    transform = get_transforms(config)

    try:
        train_dataset = datasets.FashionMNIST(
            root=str(root),
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.FashionMNIST(
            root=str(root),
            train=False,
            download=True,
            transform=transform,
        )
    except (OSError, RuntimeError) as exc:
        msg = (
            "Falha ao baixar/carregar Fashion-MNIST. "
            "Verifique conexão com a internet ou coloque os arquivos em data/."
        )
        raise RuntimeError(msg) from exc

    logger.info("Fashion-MNIST carregado: train=%d, test=%d", len(train_dataset), len(test_dataset))
    return train_dataset, test_dataset


def sample_few_shot_subset(
    train_dataset: Dataset,
    seed: int,
    k_per_class: int,
    num_classes: int,
) -> Subset:
    """Sorteia K amostras por classe; retorna Subset de K*num_classes imagens."""
    rng = np.random.default_rng(seed)
    indices_by_class: dict[int, list[int]] = {c: [] for c in range(num_classes)}

    for idx in range(len(train_dataset)):
        _, label = train_dataset[idx]
        if label in indices_by_class:
            indices_by_class[label].append(idx)

    selected: list[int] = []
    for class_id in range(num_classes):
        pool = indices_by_class[class_id]
        if len(pool) < k_per_class:
            raise ValueError(
                f"Classe {class_id} tem apenas {len(pool)} amostras; "
                f"precisamos de {k_per_class}."
            )
        chosen = rng.choice(pool, size=k_per_class, replace=False)
        selected.extend(chosen.tolist())

    return Subset(train_dataset, selected)


def split_train_val(
    subset: Subset,
    val_fraction: float,
    seed: int,
) -> tuple[Subset, Subset]:
    """Divide treino/validação estratificada por classe."""
    rng = np.random.default_rng(seed)
    labels = [subset.dataset[subset.indices[i]][1] for i in range(len(subset))]
    labels = np.array(labels)

    train_rel_indices: list[int] = []
    val_rel_indices: list[int] = []

    for class_id in np.unique(labels):
        class_positions = np.where(labels == class_id)[0]
        n_val = max(1, int(round(len(class_positions) * val_fraction)))
        shuffled = rng.permutation(class_positions)
        val_rel_indices.extend(shuffled[:n_val].tolist())
        train_rel_indices.extend(shuffled[n_val:].tolist())

    train_indices = [subset.indices[i] for i in train_rel_indices]
    val_indices = [subset.indices[i] for i in val_rel_indices]

    return Subset(subset.dataset, train_indices), Subset(subset.dataset, val_indices)


def build_dataloaders(
    train_subset: Subset,
    val_subset: Subset,
    test_dataset: Dataset,
    config: dict[str, Any],
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """DataLoaders sem augmentation."""
    batch_size = config["batch_size"]
    num_workers = config.get("num_workers", 0)
    pin_memory = config.get("pin_memory", True) and torch.cuda.is_available()

    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }

    train_loader = DataLoader(train_subset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader
