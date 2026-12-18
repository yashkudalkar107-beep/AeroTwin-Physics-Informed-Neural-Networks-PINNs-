"""AeroTwin PINN package integrating collocation, PyTorch autograd PINN, and DeepXDE."""

from scientific_ml.collocation import (
    CollocationBatch,
    generate_collocation_batch,
    sample_boundary_points,
    sample_initial_points,
    sample_interior_points,
)
from scientific_ml.deepxde_pinn import build_deepxde_model, train_deepxde_pinn
from scientific_ml.pinn_physics import PhysicsInformedHeatLoss, compute_heat_pde_residual

__all__ = [
    "CollocationBatch",
    "PhysicsInformedHeatLoss",
    "build_deepxde_model",
    "compute_heat_pde_residual",
    "generate_collocation_batch",
    "sample_boundary_points",
    "sample_initial_points",
    "sample_interior_points",
    "train_deepxde_pinn",
]
