"""Collocation, initial-condition, and boundary-condition point samplers for 3D heat PINNs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from scipy.stats import qmc

SamplingMethod = Literal["latin_hypercube", "sobol", "uniform"]


@dataclass(frozen=True)
class CollocationBatch:
    """Container for interior, initial-condition, and boundary-condition coordinates (x, y, z, t)."""

    interior: torch.Tensor
    initial: torch.Tensor
    boundary: torch.Tensor


def _sample_unit_hypercube(
    n_samples: int,
    dim: int,
    method: SamplingMethod,
    seed: int,
) -> np.ndarray:
    """Draw reproducible samples in [0, 1]^dim using LHS, Sobol, or uniform sampling."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if method == "latin_hypercube":
        sampler = qmc.LatinHypercube(d=dim, seed=seed)
        return sampler.random(n=n_samples).astype(np.float32)
    if method == "sobol":
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
        return sampler.random(n=n_samples).astype(np.float32)
    if method == "uniform":
        rng = np.random.default_rng(seed)
        return rng.uniform(0.0, 1.0, size=(n_samples, dim)).astype(np.float32)
    raise ValueError(f"Unsupported sampling method: {method!r}")


def sample_interior_points(
    n_samples: int,
    method: SamplingMethod = "latin_hypercube",
    seed: int = 42,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample interior space-time collocation points in [0, 1]^4 as (x, y, z, t)."""
    pts = _sample_unit_hypercube(n_samples, dim=4, method=method, seed=seed)
    return torch.tensor(pts, dtype=dtype, device=device)


def sample_initial_points(
    n_samples: int,
    method: SamplingMethod = "latin_hypercube",
    seed: int = 43,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample initial-condition points in [0, 1]^3 at t = 0."""
    xyz = _sample_unit_hypercube(n_samples, dim=3, method=method, seed=seed)
    t_zero = np.zeros((n_samples, 1), dtype=np.float32)
    pts = np.hstack([xyz, t_zero])
    return torch.tensor(pts, dtype=dtype, device=device)


def sample_boundary_points(
    n_samples: int,
    method: SamplingMethod = "latin_hypercube",
    seed: int = 44,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample boundary points distributed across all 6 faces of [0, 1]^3 over t in [0, 1]."""
    pts = _sample_unit_hypercube(n_samples, dim=4, method=method, seed=seed)
    rng = np.random.default_rng(seed)
    # Assign points across the 6 faces: (axis in {0,1,2}, side in {0.0, 1.0})
    face_ids = np.arange(n_samples) % 6
    rng.shuffle(face_ids)
    axes = face_ids // 2
    sides = (face_ids % 2).astype(np.float32)
    pts[np.arange(n_samples), axes] = sides
    return torch.tensor(pts, dtype=dtype, device=device)


def generate_collocation_batch(
    n_interior: int = 4096,
    n_initial: int = 1024,
    n_boundary: int = 1024,
    method: SamplingMethod = "latin_hypercube",
    seed: int = 42,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> CollocationBatch:
    """Generate a complete collocation batch for PDE, initial, and boundary enforcement."""
    return CollocationBatch(
        interior=sample_interior_points(n_interior, method=method, seed=seed, device=device, dtype=dtype),
        initial=sample_initial_points(n_initial, method=method, seed=seed + 1, device=device, dtype=dtype),
        boundary=sample_boundary_points(n_boundary, method=method, seed=seed + 2, device=device, dtype=dtype),
    )


def save_collocation_batch(batch: CollocationBatch, path: str | Path) -> Path:
    """Persist collocation arrays to a compressed .npz archive."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        interior=batch.interior.detach().cpu().numpy(),
        initial=batch.initial.detach().cpu().numpy(),
        boundary=batch.boundary.detach().cpu().numpy(),
    )
    return dest
