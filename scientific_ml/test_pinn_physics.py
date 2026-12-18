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


class _PolynomialModel(nn.Module):
    """Simple coordinate polynomial with known first and second derivatives."""

    def __init__(self) -> None:
        super().__init__()
        self.temporal = nn.Parameter(torch.tensor(1.0))
        self.spatial = nn.Parameter(torch.tensor([2.0, 3.0, 4.0]))

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        xyz = xyzt[:, :3]
        spatial = torch.sum(self.spatial * xyz**2, dim=1, keepdim=True)
        return self.temporal * xyzt[:, 3:4] + spatial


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
    total.backward()
    assert any(parameter.grad is not None for parameter in net.parameters())


def test_autograd_residual_uses_xyzt_derivatives_and_backpropagates() -> None:
    model = _PolynomialModel()
    coords = torch.tensor(
        [[0.2, 0.4, 0.6, 0.3], [0.8, 0.1, 0.5, 0.7]],
        dtype=torch.float32,
    )

    # dT/dt = 1 and the Laplacian is 2*(2 + 3 + 4) = 18.
    expected = 1.0 - DEFAULT_ALPHA * 18.0
    residual = compute_heat_pde_residual(model, coords, alpha=DEFAULT_ALPHA)
    assert torch.allclose(residual, torch.full_like(residual, expected), atol=1e-6)

    residual.square().mean().backward()
    assert model.temporal.grad is not None
    assert model.spatial.grad is not None
    assert torch.isfinite(model.temporal.grad)
    assert torch.isfinite(model.spatial.grad).all()
