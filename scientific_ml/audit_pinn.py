"""Mid-project Physics Audit comparing PINN PDE compliance and accuracy against the MLP baseline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("DDE_BACKEND", "pytorch")

import torch
import torch.nn as nn

try:
    from scientific_ml.collocation import sample_boundary_points, sample_initial_points, sample_interior_points
    from scientific_ml.model import load_temperature_checkpoint
    from scientific_ml.pinn_physics import AMPLITUDE_K, BASE_TEMP_K, DEFAULT_ALPHA, analytical_temperature, compute_heat_pde_residual
    from scientific_ml.train_pinn import PINN
except ImportError:
    from collocation import sample_boundary_points, sample_initial_points, sample_interior_points
    from model import load_temperature_checkpoint
    from pinn_physics import AMPLITUDE_K, BASE_TEMP_K, DEFAULT_ALPHA, analytical_temperature, compute_heat_pde_residual
    from train_pinn import PINN

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ScaledMLPAdapter(nn.Module):
    """Wrap normalized TemperatureMLP so autograd differentiates physical Kelvin output."""

    def __init__(self, mlp: nn.Module, target_mean: float, target_std: float) -> None:
        super().__init__()
        self.mlp = mlp
        self.target_mean = target_mean
        self.target_std = target_std

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return self.mlp(xyzt) * self.target_std + self.target_mean


def evaluate_model_physics(
    model: nn.Module,
    interior_pts: torch.Tensor,
    core_pts: torch.Tensor,
    ic_pts: torch.Tensor,
    bc_pts: torch.Tensor,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, float]:
    """Compute temperature error and PDE residual metrics across held-out regions."""
    model.eval()

    with torch.no_grad():
        pred_int = model(interior_pts)
        true_int = analytical_temperature(interior_pts, alpha=alpha)
        err_int = pred_int - true_int

        pred_core = model(core_pts)
        true_core = analytical_temperature(core_pts, alpha=alpha)
        err_core = pred_core - true_core

        pred_ic = model(ic_pts)
        true_ic = analytical_temperature(ic_pts, alpha=alpha)
        ic_mae = float(torch.mean(torch.abs(pred_ic - true_ic)).item())

        pred_bc = model(bc_pts)
        bc_mae = float(torch.mean(torch.abs(pred_bc - BASE_TEMP_K)).item())

        ss_res = float(torch.sum(err_int**2).item())
        ss_tot = float(torch.sum((true_int - torch.mean(true_int)) ** 2).item())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    res_int = compute_heat_pde_residual(model, interior_pts, alpha=alpha)
    res_core = compute_heat_pde_residual(model, core_pts, alpha=alpha)

    return {
        "interior_temp_mae_k": float(torch.mean(torch.abs(err_int)).item()),
        "interior_temp_rmse_k": float(torch.sqrt(torch.mean(err_int**2)).item()),
        "interior_r2": r2,
        "core_temp_mae_k": float(torch.mean(torch.abs(err_core)).item()),
        "core_temp_rmse_k": float(torch.sqrt(torch.mean(err_core**2)).item()),
        "interior_pde_mae": float(torch.mean(torch.abs(res_int)).item()),
        "interior_pde_rms": float(torch.sqrt(torch.mean(res_int**2)).item()),
        "interior_pde_max": float(torch.max(torch.abs(res_int)).item()),
        "core_pde_rms": float(torch.sqrt(torch.mean(res_core**2)).item()),
        "ic_mae_k": ic_mae,
        "bc_mae_k": bc_mae,
    }


def _load_deepxde_adapter(ckpt_path: Path, device: torch.device) -> nn.Module | None:
    if not ckpt_path.exists():
        return None
    prev_device = torch.get_default_device() if hasattr(torch, "get_default_device") else "cpu"
    from deepxde.nn import FNN  # lazy import after DDE_BACKEND is set

    if hasattr(torch, "set_default_device"):
        torch.set_default_device(prev_device)

    net = FNN([4, 64, 64, 64, 64, 1], "tanh", "Glorot normal")
    net.apply_output_transform(lambda _x, y: BASE_TEMP_K + AMPLITUDE_K * y)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    net.load_state_dict(state)
    net.to(device)
    net.eval()
    return net


def run_physics_audit(
    device: torch.device | str = DEVICE,
    pinn_checkpoint: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Run held-out zero-training-data physics audit across MLP and PINN models."""
    target_device = torch.device(device)

    # Independent held-out Sobol test regions (never used during PINN or MLP training)
    interior_pts = sample_interior_points(2048, method="sobol", seed=2026, device=target_device)
    # Focused interior core [0.25, 0.75]^3 x [0.25, 0.75] away from boundaries/IC
    core_pts = 0.25 + 0.50 * sample_interior_points(1024, method="sobol", seed=2027, device=target_device)
    ic_pts = sample_initial_points(1024, method="sobol", seed=2028, device=target_device)
    bc_pts = sample_boundary_points(1024, method="sobol", seed=2029, device=target_device)

    models: dict[str, nn.Module] = {}

    mlp_path = OUTPUT_DIR / "temperature_mlp.pth"
    if mlp_path.exists():
        mlp, mean, std = load_temperature_checkpoint(mlp_path, device=target_device)
        models["Supervised MLP"] = ScaledMLPAdapter(mlp, mean, std)

    pinn_path = (
        Path(pinn_checkpoint)
        if pinn_checkpoint is not None
        else OUTPUT_DIR / "temperature_pinn.pt"
    )
    if pinn_path.exists():
        pinn = PINN().to(target_device)
        pinn.load_state_dict(
            torch.load(
                pinn_path,
                map_location=target_device,
                weights_only=True,
            )
        )
        models["PyTorch PINN"] = pinn
    dde_model = _load_deepxde_adapter(OUTPUT_DIR / "deepxde_pinn.pt", target_device)
    if dde_model is not None:
        models["DeepXDE PINN"] = dde_model

    if not models:
        raise FileNotFoundError(f"No trained checkpoints found in {OUTPUT_DIR}")

    report: dict[str, dict[str, float]] = {}
    for name, mdl in models.items():
        report[name] = evaluate_model_physics(
            mdl,
            interior_pts=interior_pts,
            core_pts=core_pts,
            ic_pts=ic_pts,
            bc_pts=bc_pts,
        )

    print("\nAeroTwin Mid-Project Physics Audit (Held-Out Sobol Regions)")
    print("=" * 94)
    print(
        f"{'Model':<16} | {'MAE (K)':>9} | {'RMSE (K)':>9} | {'R2':>8} | "
        f"{'PDE RMS':>10} | {'Core PDE':>10} | {'BC MAE':>8} | {'IC MAE':>8}"
    )
    print("-" * 94)
    for name, m in report.items():
        print(
            f"{name:<16} | {m['interior_temp_mae_k']:>9.4f} | {m['interior_temp_rmse_k']:>9.4f} | "
            f"{m['interior_r2']:>8.5f} | {m['interior_pde_rms']:>10.4f} | "
            f"{m['core_pde_rms']:>10.4f} | {m['bc_mae_k']:>8.4f} | {m['ic_mae_k']:>8.4f}"
        )
    print("=" * 94)

    summary: dict[str, Any] = {"models": report}
    if "Supervised MLP" in report and "PyTorch PINN" in report:
        mlp_pde = report["Supervised MLP"]["interior_pde_rms"]
        pinn_pde = report["PyTorch PINN"]["interior_pde_rms"]
        reduction = mlp_pde / max(pinn_pde, 1e-12)
        summary["pde_rms_reduction_vs_mlp"] = round(reduction, 2)
        print(f"Physics Audit Verdict: PyTorch PINN reduces PDE residual RMS by {reduction:.2f}x vs. Supervised MLP.")

    audit_path = (
        Path(report_path)
        if report_path is not None
        else OUTPUT_DIR / "physics_audit.json"
    )

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(summary, indent=2))

    print(f"Saved audit report -> {audit_path}")
    return summary


def main() -> None:
    run_physics_audit()


if __name__ == "__main__":
    main()
