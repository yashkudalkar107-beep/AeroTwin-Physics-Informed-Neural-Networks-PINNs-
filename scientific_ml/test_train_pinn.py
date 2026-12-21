"""Small integration checks for the PyTorch PINN training workflow."""

from __future__ import annotations

import torch
from pathlib import Path

from scientific_ml import train_pinn
from scientific_ml.pinn_physics import PhysicsInformedHeatLoss


def test_training_uses_collocation_roles_and_updates_model(monkeypatch) -> None:
    torch.manual_seed(7)
    initial_model = train_pinn.PINN()
    initial_parameters = [p.detach().clone() for p in initial_model.parameters()]

    observed: dict[str, torch.Tensor] = {}
    interior_batches: list[torch.Tensor] = []
    real_loss = PhysicsInformedHeatLoss

    class RecordingLoss(real_loss):
        def forward(self, model, interior_xyzt, ic_xyzt, ic_target, bc_xyzt, bc_target):
            observed.update(
                interior=interior_xyzt.detach().clone(),
                initial=ic_xyzt.detach().clone(),
                ic_target=ic_target.detach().clone(),
                boundary=bc_xyzt.detach().clone(),
                bc_target=bc_target.detach().clone(),
            )
            interior_batches.append(interior_xyzt.detach().clone())
            return super().forward(model, interior_xyzt, ic_xyzt, ic_target, bc_xyzt, bc_target)

    monkeypatch.setattr(train_pinn, "PhysicsInformedHeatLoss", RecordingLoss)
    monkeypatch.setattr(torch, "save", lambda *args, **kwargs: None)
    monkeypatch.setattr(Path, "write_text", lambda *args, **kwargs: 0)
    real_interior = train_pinn.sample_interior_points
    # Keep held-out evaluation tiny too; training batch sampling remains unchanged.
    monkeypatch.setattr(
        train_pinn,
        "sample_interior_points",
        lambda count, **kwargs: real_interior(min(count, 8), **kwargs),
    )

    result = train_pinn.train_forward_pinn(
        adam_epochs=5,
        lbfgs_outer_steps=0,
        n_interior=4,
        n_initial=3,
        n_boundary=6,
        seed=7,
        device="cpu",
        output_dir=Path(__file__).resolve().parent / "outputs",
        resample_interval=2,
    )

    assert result["history"]
    report = result["history"][-1]
    assert all(torch.isfinite(torch.tensor(report[key])) for key in ("loss_total", "loss_pde", "loss_ic", "loss_bc"))
    assert observed["interior"].shape == (4, 4)
    assert observed["initial"].shape == (3, 4)
    assert torch.equal(observed["initial"][:, 3], torch.zeros(3))
    assert observed["boundary"].shape == (6, 4)
    assert torch.any((observed["boundary"][:, :3] == 0) | (observed["boundary"][:, :3] == 1), dim=1).all()
    assert torch.allclose(observed["ic_target"], train_pinn.analytical_temperature(observed["initial"]))
    assert torch.equal(observed["bc_target"], torch.full((6, 1), train_pinn.BASE_TEMPERATURE))
    assert any(not torch.equal(old, new) for old, new in zip(initial_parameters, result["model"].parameters()))
    assert len(interior_batches) == 5
    assert torch.equal(interior_batches[0], interior_batches[1])
    assert not torch.equal(interior_batches[1], interior_batches[2])
    assert torch.equal(interior_batches[2], interior_batches[3])
    assert not torch.equal(interior_batches[3], interior_batches[4])
