"""Verification tests for the shared TemperatureMLP architecture and checkpoint helper."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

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


def test_checkpoint_roundtrip() -> None:
    model = TemperatureMLP()
    temp_parent = Path(os.environ["LOCALAPPDATA"]) / "Temp"
    fd, temp_name = tempfile.mkstemp(prefix="aerotwin_checkpoint_", suffix=".pth", dir=temp_parent)
    os.close(fd)
    ckpt_path = Path(temp_name)
    try:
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
        assert ckpt_path.is_file()
        assert ckpt_path.stat().st_size > 0
        loaded, mean, std = load_temperature_checkpoint(ckpt_path, device="cpu")
        assert mean == 350.0
        assert std == 50.0
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), loaded.parameters()))
        x = torch.rand((3, 4), dtype=torch.float32)
        with torch.no_grad():
            assert torch.allclose(model(x), loaded(x), rtol=1e-6, atol=1e-7)
    finally:
        if ckpt_path.exists():
            ckpt_path.unlink()
