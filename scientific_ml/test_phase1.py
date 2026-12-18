"""Unit tests for Phase 1 collocation sampling, DeepXDE problem setup, and Physics Audit metrics."""

from __future__ import annotations

import torch

from scientific_ml.audit_pinn import evaluate_model_physics
from scientific_ml.collocation import (
    generate_collocation_batch,
    sample_boundary_points,
    sample_initial_points,
    sample_interior_points,
)
from scientific_ml.deepxde_pinn import build_deepxde_model
from scientific_ml.pinn_physics import DEFAULT_ALPHA, analytical_temperature


class _ExactAnalyticalWrapper(torch.nn.Module):
    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return analytical_temperature(xyzt, alpha=DEFAULT_ALPHA)


def test_collocation_samplers_respect_domain_and_faces() -> None:
    for method in ("latin_hypercube", "sobol", "uniform"):
        batch = generate_collocation_batch(n_interior=64, n_initial=32, n_boundary=36, method=method)
        assert batch.interior.shape == (64, 4)
        assert torch.all((batch.interior >= 0.0) & (batch.interior <= 1.0))

        assert batch.initial.shape == (32, 4)
        assert torch.allclose(batch.initial[:, 3], torch.zeros(32))

        assert batch.boundary.shape == (36, 4)
        xyz_bc = batch.boundary[:, :3]
        on_face = torch.any((xyz_bc == 0.0) | (xyz_bc == 1.0), dim=1)
        assert torch.all(on_face)


def test_deepxde_model_builds_with_pytorch_backend() -> None:
    model, data = build_deepxde_model(num_domain=32, num_boundary=12, num_initial=12, seed=42)
    assert model is not None
    assert data is not None
    sample = torch.rand((4, 4), dtype=torch.float32)
    out = model.net(sample)
    assert out.shape == (4, 1)


def test_physics_audit_scores_exact_solution_near_zero_error() -> None:
    interior = sample_interior_points(32, method="sobol", seed=1)
    core = 0.25 + 0.5 * sample_interior_points(16, method="sobol", seed=2)
    ic = sample_initial_points(16, method="sobol", seed=3)
    bc = sample_boundary_points(18, method="sobol", seed=4)

    metrics = evaluate_model_physics(_ExactAnalyticalWrapper(), interior, core, ic, bc)
    assert metrics["interior_temp_mae_k"] < 1e-4
    assert metrics["interior_pde_rms"] < 1e-4
    assert metrics["core_pde_rms"] < 1e-4
    assert metrics["bc_mae_k"] < 1e-4
    assert metrics["ic_mae_k"] < 1e-4
