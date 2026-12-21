"""Unit tests for Phase 1 collocation sampling, DeepXDE problem setup, and Physics Audit metrics."""

from __future__ import annotations

import torch
import numpy as np

from scientific_ml import deepxde_pinn
from scientific_ml.deepxde_pinn import dde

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
        assert torch.all((batch.initial[:, :3] >= 0.0) & (batch.initial[:, :3] <= 1.0))
        assert torch.allclose(batch.initial[:, 3], torch.zeros(32))

        assert batch.boundary.shape == (36, 4)
        assert torch.all((batch.boundary >= 0.0) & (batch.boundary <= 1.0))
        xyz_bc = batch.boundary[:, :3]
        on_face = torch.any((xyz_bc == 0.0) | (xyz_bc == 1.0), dim=1)
        assert torch.all(on_face)

    first = sample_interior_points(4096, method="uniform", seed=123)
    second = sample_interior_points(4096, method="uniform", seed=123)
    different_seed = sample_interior_points(4096, method="uniform", seed=124)
    assert first.shape == (4096, 4)
    assert torch.equal(first, second)
    assert not torch.equal(first, different_seed)


def test_deepxde_model_builds_with_pytorch_backend() -> None:
    assert deepxde_pinn.os.environ["DDE_BACKEND"] == "pytorch"
    assert dde.backend.backend_name == "pytorch"
    if hasattr(torch, "get_default_device"):
        assert torch.device(torch.get_default_device()).type == "cpu"
    model, data = build_deepxde_model(num_domain=32, num_boundary=12, num_initial=12, seed=42)
    assert model is not None
    assert data is not None
    sample = torch.rand((4, 4), dtype=torch.float32)
    out = model.net(sample)
    assert out.shape == (4, 1)
    assert torch.isfinite(out).all()

    # Confirm the DeepXDE boundary data are on cube faces and the initial data
    # are at t=0, with target temperatures matching the stated conditions.
    bc_count, ic_count = data.num_bcs
    bc_points = data.train_x_bc[:bc_count]
    ic_points = data.train_x_bc[bc_count : bc_count + ic_count]
    assert np.any((bc_points[:, :3] == 0.0) | (bc_points[:, :3] == 1.0), axis=1).all()
    assert np.allclose(ic_points[:, 3], 0.0)
    bc_targets = data.bcs[0].func(data.train_x_bc, 0, bc_count, None)
    ic_targets = data.bcs[1].func(data.train_x_bc, bc_count, bc_count + ic_count, None)
    assert torch.allclose(bc_targets, torch.full_like(bc_targets, 300.0))
    expected_initial = analytical_temperature(torch.as_tensor(ic_points, dtype=torch.float32))
    assert torch.allclose(ic_targets, expected_initial, atol=1e-5)

    # Evaluate DeepXDE's actual PDE callback on the exact analytical field.
    coords = torch.tensor([[0.2, 0.3, 0.4, 0.5], [0.6, 0.8, 0.1, 0.2]], requires_grad=True)
    exact_residual = data.pde(coords, analytical_temperature(coords))
    assert torch.max(torch.abs(exact_residual)).item() < 1e-6


def test_deepxde_solver_runs_one_small_train_step_and_evaluates() -> None:
    model, data = build_deepxde_model(num_domain=16, num_boundary=8, num_initial=8, seed=7)
    model.compile("adam", lr=1e-3)
    history, _ = model.train(iterations=1, display_every=1)
    assert len(history.steps) == 2  # Initial evaluation plus one optimizer step.

    points = np.array([[0.2, 0.3, 0.4, 0.5], [0.7, 0.6, 0.5, 0.1]], dtype=np.float32)
    prediction = model.predict(points)
    residual = model.predict(points, operator=data.pde)
    assert prediction.shape == (2, 1)
    assert residual.shape == (2, 1)
    assert np.isfinite(prediction).all()
    assert np.isfinite(residual).all()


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
