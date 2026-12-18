"""Shared PyTorch model definition and checkpoint helpers for AeroTwin."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch import nn


class TemperatureMLP(nn.Module):
    """Fully connected network mapping (x, y, z, t) to scalar temperature."""

    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        out_features: int = 1,
    ) -> None:
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be at least 1")

        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.out_features = out_features

        layers: list[nn.Module] = [nn.Linear(in_features, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_features))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


TemperaturePINN = TemperatureMLP


def load_temperature_checkpoint(
    model_path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[TemperatureMLP, float, float]:
    """Load a saved TemperatureMLP checkpoint and its normalization stats."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    config = checkpoint.get("model_config", {})
    model = TemperatureMLP(
        in_features=int(config.get("in_features", 4)),
        hidden_dim=int(config.get("hidden_dim", 64)),
        num_hidden_layers=int(config.get("num_hidden_layers", 4)),
        out_features=int(config.get("out_features", 1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, float(checkpoint["target_mean"]), float(checkpoint["target_std"])
