"""Reproducible synthetic samples from a closed-form 3D heat equation solution."""

from pathlib import Path
from typing import Tuple

import numpy as np

import utils.transport
import utils.session
ALPHA = 0.01


def analytical_temperature(coordinates: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Evaluate T=300+500 exp(-3 alpha pi^2 t) sin(pi x)sin(pi y)sin(pi z)."""
    points = np.asarray(coordinates, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("coordinates must have shape (n, 4) in [x, y, z, t] order")
    if not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
        raise ValueError("all coordinates and time values must be finite and in [0, 1]")
    x, y, z, t = points.T
    values = 300.0 + 500.0 * np.exp(-3.0 * alpha * np.pi**2 * t) * np.sin(np.pi*x) * np.sin(np.pi*y) * np.sin(np.pi*z)
    return values.astype(np.float32).reshape(-1, 1)


def generate_dataset(n_samples: int = 12000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Return validated float32 inputs (N,4) and temperatures (N,1)."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(seed)
    inputs = rng.uniform(0.0, 1.0, size=(n_samples, 4)).astype(np.float32)
    targets = analytical_temperature(inputs)
    if inputs.dtype != np.float32 or targets.dtype != np.float32 or targets.shape != (n_samples, 1):
        raise RuntimeError("generated dataset failed its dtype or shape checks")
    if not np.isfinite(targets).all() or np.any(targets < 300.0) or np.any(targets > 800.0):
        raise RuntimeError("generated temperatures are outside expected analytical bounds")
    return inputs, targets


def save_dataset(path: str = "scientific_ml/data/heat_dataset.npz", n_samples: int = 12000, seed: int = 42) -> Path:
    """Generate and save compressed arrays, creating parent directories as needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    inputs, targets = generate_dataset(n_samples, seed)
    np.savez_compressed(destination, inputs=inputs, targets=targets)
    return destination

if __name__ == "__main__":
    saved = save_dataset()
    print(f"Saved 12,000 synthetic analytical samples to {saved}")
