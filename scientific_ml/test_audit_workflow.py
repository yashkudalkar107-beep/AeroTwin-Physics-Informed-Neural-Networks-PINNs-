import json

import torch

from scientific_ml import audit_pinn


def test_audit_fails_when_no_checkpoints_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_pinn, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(
        audit_pinn, "_load_deepxde_adapter", lambda *args: None
    )

    try:
        audit_pinn.run_physics_audit(device="cpu")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass


def test_audit_writes_report_and_compares_mlp_with_pinn(
    tmp_path, monkeypatch
):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()

    mlp_path = output_dir / "temperature_mlp.pth"
    pinn_path = output_dir / "temperature_pinn.pt"

    mlp_path.touch()
    torch.save({}, pinn_path)

    monkeypatch.setattr(audit_pinn, "OUTPUT_DIR", output_dir)

    # Lightweight mock models: no training or real checkpoint inference.
    monkeypatch.setattr(
        audit_pinn,
        "load_temperature_checkpoint",
        lambda *args, **kwargs: (torch.nn.Identity(), 0.0, 1.0),
    )
    monkeypatch.setattr(
        audit_pinn, "PINN", lambda: torch.nn.Identity()
    )
    monkeypatch.setattr(
        audit_pinn, "_load_deepxde_adapter", lambda *args: None
    )

    # Small deterministic point sets.
    def fake_points(n, **kwargs):
        return torch.zeros((n, 4))

    monkeypatch.setattr(audit_pinn, "sample_interior_points", fake_points)
    monkeypatch.setattr(audit_pinn, "sample_initial_points", fake_points)
    monkeypatch.setattr(audit_pinn, "sample_boundary_points", fake_points)

    # Simulate MLP and PINN audit results.
    results = [
        {"interior_pde_rms": 4.0, "interior_temp_mae_k": 3.0,
         "interior_temp_rmse_k": 3.5, "interior_r2": 0.9,
         "core_pde_rms": 4.0, "bc_mae_k": 2.0, "ic_mae_k": 2.0},
        {"interior_pde_rms": 1.0, "interior_temp_mae_k": 1.0,
         "interior_temp_rmse_k": 1.5, "interior_r2": 0.99,
         "core_pde_rms": 1.0, "bc_mae_k": 1.0, "ic_mae_k": 1.0},
    ]

    calls = iter(results)
    monkeypatch.setattr(
        audit_pinn,
        "evaluate_model_physics",
        lambda *args, **kwargs: next(calls),
    )

    report_path = tmp_path / "reports" / "audit.json"

    summary = audit_pinn.run_physics_audit(
        device="cpu",
        report_path=report_path,
    )

    assert report_path.exists()
    saved_report = json.loads(report_path.read_text())

    assert "Supervised MLP" in saved_report["models"]
    assert "PyTorch PINN" in saved_report["models"]
    assert summary["pde_rms_reduction_vs_mlp"] == 4.0
    assert saved_report["pde_rms_reduction_vs_mlp"] == 4.0
