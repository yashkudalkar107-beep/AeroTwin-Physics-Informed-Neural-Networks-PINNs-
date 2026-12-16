"""Physics-Informed Neural Network (PINN) PDE residual, IC, and BC constraints for 3D heat conduction."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

DEFAULT_ALPHA = 0.01
BASE_TEMP_K = 300.0
AMPLITUDE_K = 500.0


def compute_heat_pde_residual(
    model: nn.Module,
    coords_xyzt: torch.Tensor,
    alpha: float = DEFAULT_ALPHA,
) -> torch.Tensor:
    """Compute 3D transient heat PDE residual: dT/dt - alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)."""
    coords = coords_xyzt.detach().requires_grad_(True)
    temp = model(coords)
    first_grads = torch.autograd.grad(
        outputs=temp,
        inputs=coords,
        grad_outputs=torch.ones_like(temp),
        create_graph=True,
        retain_graph=True,
    )[0]
    d_t = first_grads[:, 3:4]
    laplacian = torch.zeros_like(d_t)
    for dim in range(3):
        d_x = first_grads[:, dim : dim + 1]
        d2_x = torch.autograd.grad(
            outputs=d_x,
            inputs=coords,
            grad_outputs=torch.ones_like(d_x),
            create_graph=True,
            retain_graph=True,
        )[0][:, dim : dim + 1]
        laplacian = laplacian + d2_x
    return d_t - alpha * laplacian


def analytical_temperature(coords_xyzt: torch.Tensor, alpha: float = DEFAULT_ALPHA) -> torch.Tensor:
    """Closed-form benchmark from README: T = 300 + 500 * exp(-3*alpha*pi^2*t) * sin(pi*x)*sin(pi*y)*sin(pi*z)."""
    x, y, z, t = coords_xyzt[:, 0:1], coords_xyzt[:, 1:2], coords_xyzt[:, 2:3], coords_xyzt[:, 3:4]
    decay = torch.exp(-3.0 * alpha * (math.pi**2) * t)
    spatial = torch.sin(math.pi * x) * torch.sin(math.pi * y) * torch.sin(math.pi * z)
    return BASE_TEMP_K + AMPLITUDE_K * decay * spatial


class PhysicsInformedHeatLoss(nn.Module):
    """Composite PINN loss combining PDE residual, initial condition, and boundary condition MSE."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, w_pde: float = 1.0, w_ic: float = 1.0, w_bc: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.w_pde = w_pde
        self.w_ic = w_ic
        self.w_bc = w_bc
        self._mse = nn.MSELoss()

    def forward(
        self,
        model: nn.Module,
        interior_xyzt: torch.Tensor,
        ic_xyzt: torch.Tensor,
        ic_target: torch.Tensor,
        bc_xyzt: torch.Tensor,
        bc_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pde_res = compute_heat_pde_residual(model, interior_xyzt, alpha=self.alpha)
        loss_pde = torch.mean(pde_res**2)
        loss_ic = self._mse(model(ic_xyzt), ic_target)
        loss_bc = self._mse(model(bc_xyzt), bc_target)
        total = self.w_pde * loss_pde + self.w_ic * loss_ic + self.w_bc * loss_bc
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_pde": float(loss_pde.detach().item()),
            "loss_ic": float(loss_ic.detach().item()),
            "loss_bc": float(loss_bc.detach().item()),
        }
