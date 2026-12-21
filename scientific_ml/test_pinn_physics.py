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


def test_analytical_autograd_derivatives_match_closed_form_in_float64() -> None:
    alpha = DEFAULT_ALPHA
    coords = torch.tensor(
        [[0.13, 0.37, 0.81, 0.0], [0.42, 0.68, 0.29, 0.35], [0.91, 0.22, 0.56, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    temperature = analytical_temperature(coords, alpha=alpha)
    first = torch.autograd.grad(temperature.sum(), coords, create_graph=True)[0]

    x, y, z, t = coords.unbind(dim=1)
    decay = torch.exp(-3.0 * alpha * torch.pi**2 * t)
    scale = 500.0 * decay
    sx, sy, sz = torch.sin(torch.pi * x), torch.sin(torch.pi * y), torch.sin(torch.pi * z)
    cx, cy, cz = torch.cos(torch.pi * x), torch.cos(torch.pi * y), torch.cos(torch.pi * z)
    expected_first = torch.stack(
        (
            scale * torch.pi * cx * sy * sz,
            scale * torch.pi * sx * cy * sz,
            scale * torch.pi * sx * sy * cz,
            -3.0 * alpha * torch.pi**2 * scale * sx * sy * sz,
        ),
        dim=1,
    )
    assert torch.isfinite(first).all()
    assert torch.allclose(first, expected_first, rtol=1e-12, atol=1e-12)

    expected_second = -torch.pi**2 * scale[:, None] * torch.stack((sx * sy * sz,) * 3, dim=1)
    second = torch.stack(
        [torch.autograd.grad(first[:, dim].sum(), coords, create_graph=True)[0][:, dim] for dim in range(3)],
        dim=1,
    )
    assert torch.isfinite(second).all()
    assert torch.allclose(second, expected_second, rtol=1e-12, atol=1e-12)


def test_analytical_residual_is_finite_and_near_zero_at_early_and_late_times() -> None:
    coords = torch.tensor(
        [[0.1, 0.2, 0.3, 0.0], [0.25, 0.5, 0.75, 0.5], [0.9, 0.6, 0.4, 1.0]],
        dtype=torch.float64,
    )
    residual = compute_heat_pde_residual(_ExactAnalyticalModel(), coords, alpha=DEFAULT_ALPHA)
    assert torch.isfinite(residual).all()
    assert torch.max(torch.abs(residual)).item() < 1e-10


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
