"""Forward 3D heat PINN training with collocation sampling, PhysicsInformedHeatLoss, Adam warmup, and L-BFGS."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

try:
    from scientific_ml.collocation import (
        SamplingMethod,
        generate_collocation_batch,
        sample_boundary_points as _sample_boundary_points,
        sample_initial_points as _sample_initial_points,
        sample_interior_points,
    )
    from scientific_ml.model import TemperatureMLP
    from scientific_ml.pinn_physics import (
        AMPLITUDE_K,
        BASE_TEMP_K,
        DEFAULT_ALPHA,
        PhysicsInformedHeatLoss,
        analytical_temperature,
        compute_heat_pde_residual,
    )
except ImportError:  # Support direct execution as `python scientific_ml/train_pinn.py`
    from collocation import (
        SamplingMethod,
        generate_collocation_batch,
        sample_boundary_points as _sample_boundary_points,
        sample_initial_points as _sample_initial_points,
        sample_interior_points,
    )
    from model import TemperatureMLP
    from pinn_physics import (
        AMPLITUDE_K,
        BASE_TEMP_K,
        DEFAULT_ALPHA,
        PhysicsInformedHeatLoss,
        analytical_temperature,
        compute_heat_pde_residual,
    )

ALPHA = DEFAULT_ALPHA
BASE_TEMPERATURE = BASE_TEMP_K
TEMPERATURE_AMPLITUDE = AMPLITUDE_K
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PINN(nn.Module):
    """4x64 Tanh PINN outputting physical temperature in Kelvin."""

    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        out_features: int = 1,
    ) -> None:
        super().__init__()
        self.backbone = TemperatureMLP(
            in_features=in_features,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            out_features=out_features,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return BASE_TEMPERATURE + TEMPERATURE_AMPLITUDE * self.backbone(x)


def physics_residual(model: nn.Module, points: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    """Backward-compatible wrapper around compute_heat_pde_residual."""
    return compute_heat_pde_residual(model, points, alpha=alpha)


def sample_initial_points(count: int, device: torch.device | str = DEVICE) -> torch.Tensor:
    """Backward-compatible initial-condition sampler for optimize_pinn.py."""
    return _sample_initial_points(count, method="uniform", device=device)


def sample_boundary_points(count: int, device: torch.device | str = DEVICE) -> torch.Tensor:
    """Backward-compatible boundary-condition sampler for optimize_pinn.py."""
    return _sample_boundary_points(count, method="uniform", device=device)


def train_forward_pinn(
    adam_epochs: int = 1000,
    lbfgs_outer_steps: int = 20,
    lbfgs_max_iter: int = 50,
    adam_lr: float = 1e-3,
    n_interior: int = 2048,
    n_initial: int = 512,
    n_boundary: int = 512,
    sampling_method: SamplingMethod = "latin_hypercube",
    w_pde: float = 10.0,
    w_ic: float = 1.0,
    w_bc: float = 1.0,
    seed: int = 42,
    device: torch.device | str = DEVICE,
    output_dir: str | Path | None = None,
    resample_interval: int | None = None,
) -> dict[str, Any]:
    """Train a PINN, optionally refreshing its collocation batch every N Adam epochs."""
    if resample_interval is not None and resample_interval < 1:
        raise ValueError("resample_interval must be positive or None")
    torch.manual_seed(seed)
    np.random.seed(seed)
    target_device = torch.device(device)

    model = PINN().to(target_device)
    loss_fn = PhysicsInformedHeatLoss(alpha=ALPHA, w_pde=w_pde, w_ic=w_ic, w_bc=w_bc)

    batch = generate_collocation_batch(
        n_interior=n_interior,
        n_initial=n_initial,
        n_boundary=n_boundary,
        method=sampling_method,
        seed=seed,
        device=target_device,
    )
    ic_target = analytical_temperature(batch.initial, alpha=ALPHA)
    bc_target = torch.full((len(batch.boundary), 1), BASE_TEMPERATURE, dtype=torch.float32, device=target_device)

    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    # Stage 1: Adam warmup
    optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, adam_epochs), eta_min=1e-4)

    print(f"Training Forward PINN on {target_device} ({sampling_method}: {n_interior} interior, {n_initial} IC, {n_boundary} BC)")
    for epoch in range(1, adam_epochs + 1):
        if resample_interval is not None and epoch > 1 and (epoch - 1) % resample_interval == 0:
            batch = generate_collocation_batch(
                n_interior=n_interior,
                n_initial=n_initial,
                n_boundary=n_boundary,
                method=sampling_method,
                seed=seed + epoch,
                device=target_device,
            )
            ic_target = analytical_temperature(batch.initial, alpha=ALPHA)
            bc_target = torch.full(
                (len(batch.boundary), 1), BASE_TEMPERATURE, dtype=torch.float32, device=target_device
            )
        model.train()
        optimizer.zero_grad()
        total_loss, breakdown = loss_fn(
            model,
            batch.interior,
            batch.initial,
            ic_target,
            batch.boundary,
            bc_target,
        )
        if not torch.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite PINN loss at Adam epoch {epoch}: {breakdown}")
        total_loss.backward()
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
            raise FloatingPointError(f"Non-finite PINN gradient at Adam epoch {epoch}")
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % 100 == 0 or epoch == adam_epochs:
            record = {"stage": "adam", "step": epoch, **breakdown}
            history.append(record)
            print(
                f"[Adam {epoch:4d}/{adam_epochs}] "
                f"Total: {breakdown['loss_total']:.4f} | "
                f"PDE: {breakdown['loss_pde']:.4f} | "
                f"IC: {breakdown['loss_ic']:.4f} | "
                f"BC: {breakdown['loss_bc']:.4f}"
            )

    # Stage 2: L-BFGS refinement
    if lbfgs_outer_steps > 0 and lbfgs_max_iter > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_max_iter,
            max_eval=int(lbfgs_max_iter * 1.25),
            history_size=50,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )
        lbfgs_eval_counter = {"count": 0}

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            total_loss, _ = loss_fn(
                model,
                batch.interior,
                batch.initial,
                ic_target,
                batch.boundary,
                bc_target,
            )
            if not torch.isfinite(total_loss):
                raise FloatingPointError("Non-finite PINN loss during L-BFGS optimization")
            total_loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
                raise FloatingPointError("Non-finite PINN gradient during L-BFGS optimization")
            lbfgs_eval_counter["count"] += 1
            return total_loss

        for step_idx in range(1, lbfgs_outer_steps + 1):
            lbfgs.step(closure)
            with torch.enable_grad():
                _, step_breakdown = loss_fn(
                    model,
                    batch.interior,
                    batch.initial,
                    ic_target,
                    batch.boundary,
                    bc_target,
                )
            history.append({"stage": "lbfgs", "step": step_idx, **step_breakdown})
            if step_idx == 1 or step_idx % 5 == 0 or step_idx == lbfgs_outer_steps:
                print(
                    f"[L-BFGS {step_idx:2d}/{lbfgs_outer_steps} ({lbfgs_eval_counter['count']} evals)] "
                    f"Total: {step_breakdown['loss_total']:.4f} | "
                    f"PDE: {step_breakdown['loss_pde']:.4f} | "
                    f"IC: {step_breakdown['loss_ic']:.4f} | "
                    f"BC: {step_breakdown['loss_bc']:.4f}"
                )

    elapsed_sec = time.perf_counter() - start_time

    # Evaluate on independent held-out Sobol points
    model.eval()
    test_pts = sample_interior_points(1024, method="sobol", seed=999, device=target_device)
    with torch.no_grad():
        preds = model(test_pts)
        actual = analytical_temperature(test_pts, alpha=ALPHA)
        mae = float(torch.mean(torch.abs(preds - actual)).item())
        rmse = float(torch.sqrt(torch.mean((preds - actual) ** 2)).item())
    residual = compute_heat_pde_residual(model, test_pts, alpha=ALPHA)
    pde_mae = float(torch.mean(torch.abs(residual)).item())
    pde_rms = float(torch.sqrt(torch.mean(residual**2)).item())

    output_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    state_path = output_dir / "temperature_pinn.pt"
    torch.save(model.state_dict(), state_path)

    bundle_path = output_dir / "temperature_pinn_bundle.pt"
    metrics = {
        "mae_k": mae,
        "rmse_k": rmse,
        "pde_residual_mae": pde_mae,
        "pde_residual_rms": pde_rms,
        "elapsed_sec": round(elapsed_sec, 3),
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "in_features": 4,
                "hidden_dim": 64,
                "num_hidden_layers": 4,
                "out_features": 1,
            },
            "alpha": ALPHA,
            "base_temperature": BASE_TEMPERATURE,
            "temperature_amplitude": TEMPERATURE_AMPLITUDE,
            "metrics": metrics,
        },
        bundle_path,
    )

    history_path = output_dir / "pinn_loss_history.json"
    history_path.write_text(json.dumps({"metrics": metrics, "history": history}, indent=2))

    print(
        f"\nForward PINN completed in {elapsed_sec:.2f}s | "
        f"Test MAE: {mae:.4f} K | Test RMSE: {rmse:.4f} K | PDE RMS: {pde_rms:.4f}"
    )
    print(f"Saved state_dict -> {state_path}")
    print(f"Saved bundle     -> {bundle_path}")
    print(f"Saved history    -> {history_path}")

    return {
        "model": model,
        "metrics": metrics,
        "history": history,
        "state_path": state_path,
        "bundle_path": bundle_path,
        "history_path": history_path,
    }


def main() -> None:
    train_forward_pinn()


if __name__ == "__main__":
    main()
