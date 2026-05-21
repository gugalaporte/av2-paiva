"""Construção do ResNet18 nos dois cenários de transfer learning."""

from __future__ import annotations

from typing import Any, Literal

import torch.nn as nn
from torch.optim import Adam, Optimizer
from torchvision.models import ResNet18_Weights, resnet18

ScenarioName = Literal["H0_feature_extraction", "H1_fine_tuning"]


def _freeze_all(model: nn.Module) -> None:
    """Congela todos os parâmetros do modelo."""
    for param in model.parameters():
        param.requires_grad = False


def build_resnet18(
    num_classes: int,
    scenario: ScenarioName,
) -> nn.Module:
    """
    ResNet18 pré-treinada no ImageNet com fc adaptada.

    H0: backbone congelado, treina apenas fc.
    H1: layer4 + fc descongelados.
    """
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)

    _freeze_all(model)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if scenario == "H0_feature_extraction":
        for param in model.fc.parameters():
            param.requires_grad = True
    elif scenario == "H1_fine_tuning":
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Cenário desconhecido: {scenario}")

    return model


def get_optimizer(
    model: nn.Module,
    scenario: ScenarioName,
    config: dict[str, Any],
) -> Optimizer:
    """Adam com LR único (H0) ou param groups layer4/fc (H1)."""
    lr_fc = config["lr_fc"]

    if scenario == "H0_feature_extraction":
        params = [p for p in model.fc.parameters() if p.requires_grad]
        return Adam(params, lr=lr_fc)

    if scenario == "H1_fine_tuning":
        lr_layer4 = config["lr_layer4"]
        return Adam(
            [
                {"params": model.layer4.parameters(), "lr": lr_layer4},
                {"params": model.fc.parameters(), "lr": lr_fc},
            ]
        )

    raise ValueError(f"Cenário desconhecido: {scenario}")
