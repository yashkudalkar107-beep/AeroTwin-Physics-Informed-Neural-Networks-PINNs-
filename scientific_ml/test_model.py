"""Verification tests for the shared TemperatureMLP architecture and checkpoint helper."""

from __future__ import annotations

from pathlib import Path

import torch

from scientific_ml.model import TemperatureMLP, TemperaturePINN, load_temperature_checkpoint


def test_default_architecture_has_four_hidden_layers_of_64_tanh() -> None:
    model = TemperatureMLP()
    assert TemperaturePINN is TemperatureMLP
    # 4 hidden layers * (Linear + Tanh) + final Linear = 9 modules
    assert len(model.network) == 9
    linear_layers = [m for m in model.network if isinstance(m, torch.nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear_layers] == [
        (4, 64),
        (64, 64),
        (64, 64),
        (64, 64),
        (64, 1),
    ]
    sample = torch.zeros((5, 4), dtype=torch.float32)
    out = model(sample)
    assert out.shape == (5, 1)


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = TemperatureMLP()
    ckpt_path = tmp_path / "test_ckpt.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "target_mean": 350.0,
            "target_std": 50.0,
            "model_config": {
                "in_features": model.in_features,
                "hidden_dim": model.hidden_dim,
                "num_hidden_layers": model.num_hidden_layers,
                "out_features": model.out_features,
            },
        },
        ckpt_path,
    )
    loaded, mean, std = load_temperature_checkpoint(ckpt_path, device="cpu")
    assert mean == 350.0
    assert std == 50.0
    x = torch.rand((3, 4), dtype=torch.float32)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))
