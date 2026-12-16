"""Verification test for 3D transient heat PDE residual and composite PINN loss."""

from __future__ import annotations

import torch
import torch.nn as nn

from scientific_ml.pinn_physics import (
    DEFAULT_ALPHA,
    PhysicsInformedHeatLoss,
    analytical_temperature,
    compute_heat_pde_residual,
)


class _ExactAnalyticalModel(nn.Module):
    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return analytical_temperature(xyzt, alpha=DEFAULT_ALPHA)


def test_analytical_solution_has_zero_pde_residual() -> None:
    coords = torch.tensor(
        [[0.25, 0.35, 0.5, 0.2], [0.6, 0.4, 0.7, 0.8]],
        dtype=torch.float32,
    )
    residual = compute_heat_pde_residual(_ExactAnalyticalModel(), coords, alpha=DEFAULT_ALPHA)
    assert torch.max(torch.abs(residual)).item() < 1e-4


def test_composite_pinn_loss_returns_finite_components() -> None:
    net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
    loss_fn = PhysicsInformedHeatLoss(alpha=DEFAULT_ALPHA)
    interior = torch.rand((32, 4), dtype=torch.float32)
    ic_pts = torch.rand((16, 4), dtype=torch.float32)
    ic_pts[:, 3] = 0.0
    bc_pts = torch.rand((16, 4), dtype=torch.float32)

    total, breakdown = loss_fn(
        net,
        interior,
        ic_pts,
        analytical_temperature(ic_pts),
        bc_pts,
        analytical_temperature(bc_pts),
    )
    assert torch.isfinite(total)
    assert breakdown["loss_pde"] >= 0.0
