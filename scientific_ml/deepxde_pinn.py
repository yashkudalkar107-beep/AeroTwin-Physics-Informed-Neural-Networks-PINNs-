"""DeepXDE (PyTorch backend) solver for the 3D transient heat equation."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_prev_default_device = torch.get_default_device() if hasattr(torch, "get_default_device") else "cpu"

# This module owns a PyTorch-backed solver. Set the backend before DeepXDE is
# imported, and fail clearly if another module already loaded a different one.
if "deepxde" in sys.modules:
    import deepxde as dde

    if dde.backend.backend_name != "pytorch":
        raise RuntimeError(
            "DeepXDE was already imported with a non-PyTorch backend; "
            "start a fresh process with DDE_BACKEND=pytorch."
        )
else:
    os.environ["DDE_BACKEND"] = "pytorch"
    import deepxde as dde

    # DeepXDE's PyTorch backend calls torch.set_default_device("cuda"/"mps") on import,
    # which breaks CPU-scoped callers/tests across the rest of the process.
    if hasattr(torch, "set_default_device"):
        torch.set_default_device(_prev_default_device)

try:
    from scientific_ml.pinn_physics import AMPLITUDE_K, BASE_TEMP_K, DEFAULT_ALPHA
except ImportError:  # Support direct execution as `python scientific_ml/deepxde_pinn.py`
    from pinn_physics import AMPLITUDE_K, BASE_TEMP_K, DEFAULT_ALPHA


def _analytical_np(x: np.ndarray, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    decay = np.exp(-3.0 * alpha * (np.pi**2) * x[:, 3:4])
    spatial = np.sin(np.pi * x[:, 0:1]) * np.sin(np.pi * x[:, 1:2]) * np.sin(np.pi * x[:, 2:3])
    return (BASE_TEMP_K + AMPLITUDE_K * decay * spatial).astype(np.float32)


def build_deepxde_model(
    alpha: float = DEFAULT_ALPHA,
    num_domain: int = 2048,
    num_boundary: int = 512,
    num_initial: int = 512,
    seed: int = 42,
) -> tuple[dde.Model, dde.data.TimePDE]:
    """Construct DeepXDE GeometryXTime, PDE residual, BC/IC, and 4x64 Tanh FNN."""
    dde.config.set_random_seed(seed)

    geom = dde.geometry.Cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    timedomain = dde.geometry.TimeDomain(0.0, 1.0)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    def pde(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dy_t = dde.grad.jacobian(y, x, i=0, j=3)
        dy_xx = dde.grad.hessian(y, x, i=0, j=0)
        dy_yy = dde.grad.hessian(y, x, i=1, j=1)
        dy_zz = dde.grad.hessian(y, x, i=2, j=2)
        return (dy_t - alpha * (dy_xx + dy_yy + dy_zz)) / AMPLITUDE_K

    def boundary_value(x: np.ndarray) -> np.ndarray:
        return np.full((len(x), 1), BASE_TEMP_K, dtype=np.float32)

    def initial_value(x: np.ndarray) -> np.ndarray:
        return _analytical_np(x, alpha=alpha)

    bc = dde.icbc.DirichletBC(geomtime, boundary_value, lambda _, on_boundary: on_boundary)
    ic = dde.icbc.IC(geomtime, initial_value, lambda _, on_initial: on_initial)

    data = dde.data.TimePDE(
        geomtime,
        pde,
        [bc, ic],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
        train_distribution="LHS",
    )

    net = dde.nn.FNN([4, 64, 64, 64, 64, 1], "tanh", "Glorot normal")
    # Scale network output into physical temperature and let boundary/IC MSE stay well-conditioned.
    net.apply_output_transform(lambda _x, y: BASE_TEMP_K + AMPLITUDE_K * y)

    model = dde.Model(data, net)
    return model, data


def train_deepxde_pinn(
    adam_iterations: int = 1000,
    use_lbfgs: bool = True,
    alpha: float = DEFAULT_ALPHA,
    num_domain: int = 2048,
    num_boundary: int = 512,
    num_initial: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Train the DeepXDE PINN with Adam warmup + optional L-BFGS and save weights/metrics."""
    start_time = time.perf_counter()
    model, _ = build_deepxde_model(
        alpha=alpha,
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
        seed=seed,
    )

    # Weight PDE higher since IC/BC are evaluated in Kelvin while PDE is normalized by AMPLITUDE_K
    loss_weights = [float(AMPLITUDE_K**2), 1.0, 1.0]
    model.compile("adam", lr=1e-3, loss_weights=loss_weights)
    losshistory, _ = model.train(iterations=adam_iterations, display_every=250)

    if use_lbfgs:
        model.compile("L-BFGS", loss_weights=loss_weights)
        losshistory, _ = model.train(display_every=100)

    elapsed_sec = time.perf_counter() - start_time

    rng = np.random.default_rng(999)
    test_pts = rng.uniform(0.0, 1.0, size=(1024, 4)).astype(np.float32)
    preds = model.predict(test_pts)
    actual = _analytical_np(test_pts, alpha=alpha)
    mae = float(np.mean(np.abs(preds - actual)))
    rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))

    # Evaluate PDE residual via DeepXDE operator
    pde_res = model.predict(test_pts, operator=model.data.pde)
    pde_rms = float(np.sqrt(np.mean((np.asarray(pde_res) * AMPLITUDE_K) ** 2)))

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "deepxde_pinn.pt"
    torch.save(model.net.state_dict(), ckpt_path)

    metrics = {
        "mae_k": mae,
        "rmse_k": rmse,
        "pde_residual_rms": pde_rms,
        "elapsed_sec": round(elapsed_sec, 3),
        "backend": dde.backend.backend_name,
    }
    history_path = output_dir / "deepxde_history.json"
    history_payload = {
        "metrics": metrics,
        "steps": [int(s) for s in losshistory.steps],
        "loss_train": [[float(v) for v in row] for row in losshistory.loss_train],
    }
    history_path.write_text(json.dumps(history_payload, indent=2))

    print(
        f"\nDeepXDE PINN completed in {elapsed_sec:.2f}s | "
        f"Test MAE: {mae:.4f} K | Test RMSE: {rmse:.4f} K | PDE RMS: {pde_rms:.4f}"
    )
    print(f"Saved weights -> {ckpt_path}")
    print(f"Saved history -> {history_path}")
    return {
        "model": model,
        "metrics": metrics,
        "checkpoint_path": ckpt_path,
        "history_path": history_path,
    }


def main() -> None:
    train_deepxde_pinn()


if __name__ == "__main__":
    main()
