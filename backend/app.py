"""FastAPI server exposing live PyTorch, DeepXDE, and Inverse PINN thermal inference."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
import time as pytime
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

os.environ.setdefault("DDE_BACKEND", "pytorch")

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from scientific_ml.inverse_pinn import InversePINN, diffusivity_to_conductivity
from scientific_ml.pinn_physics import AMPLITUDE_K, BASE_TEMP_K
from scientific_ml.train_pinn import PINN, train_forward_pinn

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "scientific_ml" / "outputs"
FRONTEND_DIR = REPO_ROOT / "frontend"
DEVICE = torch.device("cpu")
PLAYBACK_WINDOW_SEC = 10.0

DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]

ModelName = Literal["pytorch_pinn", "deepxde_pinn", "inverse_pinn"]


def _parse_allowed_origins() -> list[str]:
    raw = os.environ.get("AEROTWIN_ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class PredictFieldRequest(BaseModel):
    """Batched spatial coordinates (x, y, z in [0, 1]) and time (normalized [0,1] or 0-10 s)."""

    coords: list[list[float]] = Field(..., min_length=1, max_length=100_000)
    time: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    time_sec: Optional[float] = Field(default=None, ge=0.0, le=PLAYBACK_WINDOW_SEC)
    model: ModelName = "pytorch_pinn"

    @field_validator("coords")
    @classmethod
    def _validate_coords(cls, value: list[list[float]]) -> list[list[float]]:
        for idx, row in enumerate(value):
            if len(row) != 3:
                raise ValueError(f"Coordinate row {idx} must contain exactly 3 values [x, y, z]")
            for axis, coord in enumerate(row):
                if not math.isfinite(coord):
                    raise ValueError(f"Coordinate at row {idx}, axis {axis} must be finite (no NaN/Inf)")
                if coord < 0.0 or coord > 1.0:
                    raise ValueError(
                        f"Coordinate at row {idx}, axis {axis} ({coord}) must be normalized within [0.0, 1.0]"
                    )
        return value

    @model_validator(mode="after")
    def _resolve_time(self) -> "PredictFieldRequest":
        if self.time is None and self.time_sec is None:
            raise ValueError("Either 'time' (in [0, 1]) or 'time_sec' (in [0, 10]) must be provided")
        if self.time is not None and not math.isfinite(self.time):
            raise ValueError("'time' must be finite")
        if self.time_sec is not None and not math.isfinite(self.time_sec):
            raise ValueError("'time_sec' must be finite")
        if self.time is not None and self.time_sec is not None:
            expected_time_sec = self.time * PLAYBACK_WINDOW_SEC

            if not math.isclose(
                self.time_sec,
                expected_time_sec,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError("'time' and 'time_sec' must represent the same time")
        if self.time is None and self.time_sec is not None:
            self.time = float(self.time_sec) / PLAYBACK_WINDOW_SEC
        elif self.time_sec is None and self.time is not None:
            self.time_sec = float(self.time) * PLAYBACK_WINDOW_SEC
        return self


class PredictFieldResponse(BaseModel):
    """Predicted Kelvin temperatures and inference telemetry for the requested mesh vertices."""

    model_used: ModelName
    time: float
    time_sec: float
    vertex_count: int
    temperatures: list[float]
    min_temp_k: float
    max_temp_k: float
    mean_temp_k: float
    inference_ms: float
    cached: bool = False


class FrameCache:
    """Thread-safe LRU cache for deterministic PINN field predictions."""

    def __init__(self, max_entries: int = 128) -> None:
        self.max_entries = max_entries
        self._store: OrderedDict[tuple[str, float, bytes], tuple[list[float], float, float, float]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def make_key(model_name: str, time_norm: float, coords_tensor: torch.Tensor) -> tuple[str, float, bytes]:
        digest = hashlib.blake2b(coords_tensor.detach().cpu().contiguous().numpy().tobytes(), digest_size=16).digest()
        return (model_name, round(float(time_norm), 6), digest)

    def get(self, key: tuple[str, float, bytes]) -> Optional[tuple[list[float], float, float, float]]:
        with self._lock:
            entry = self._store.get(key)
            if entry is not None:
                self._store.move_to_end(key)
            return entry

    def set(self, key: tuple[str, float, bytes], value: tuple[list[float], float, float, float]) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter for API routes."""

    def __init__(self, max_requests: int = 600, window_sec: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> tuple[bool, int]:
        if self.max_requests <= 0:
            return True, 0
        now = pytime.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(math.ceil(self.window_sec - (now - bucket[0]))))
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def _load_pytorch_pinn(ckpt_path: Path) -> nn.Module:
    if not ckpt_path.exists():
        train_forward_pinn(
            adam_epochs=300,
            lbfgs_outer_steps=5,
            lbfgs_max_iter=30,
            n_interior=1024,
            n_initial=256,
            n_boundary=256,
            device=DEVICE,
        )
    model = PINN().to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _load_deepxde_pinn(ckpt_path: Path) -> Optional[nn.Module]:
    if not ckpt_path.exists():
        return None
    prev_device = torch.get_default_device() if hasattr(torch, "get_default_device") else "cpu"
    if "deepxde" in sys.modules:
        import deepxde as dde

        if dde.backend.backend_name != "pytorch":
            return None
    from deepxde.nn import FNN

    if hasattr(torch, "set_default_device"):
        torch.set_default_device(prev_device)

    net = FNN([4, 64, 64, 64, 64, 1], "tanh", "Glorot normal")
    net.apply_output_transform(lambda _x, y: BASE_TEMP_K + AMPLITUDE_K * y)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    net.load_state_dict(state)
    net.to(DEVICE)
    net.eval()
    return net


def _load_inverse_pinn(ckpt_path: Path) -> tuple[Optional[nn.Module], Optional[dict[str, Any]]]:
    if not ckpt_path.exists():
        return None, None
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model = InversePINN(initial_alpha=float(checkpoint.get("initial_alpha", 0.005))).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    summary_path = ckpt_path.parent / "inverse_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        est_alpha = float(model.alpha.item())
        true_alpha = float(checkpoint.get("true_alpha", 0.01))
        summary = {
            "true_alpha": true_alpha,
            "estimated_alpha": round(est_alpha, 6),
            "alpha_relative_error_pct": round(abs(est_alpha - true_alpha) / true_alpha * 100.0, 3),
            "reference_conductivity_w_mk": round(diffusivity_to_conductivity(true_alpha), 2),
            "estimated_conductivity_w_mk": round(diffusivity_to_conductivity(est_alpha), 2),
            "validation_mae_k": checkpoint.get("validation_mae_k"),
            "validation_rmse_k": checkpoint.get("validation_rmse_k"),
            "sensor_locations": [],
            "convergence_history": [],
        }
    return model, summary


def _load_audit_report(audit_path: Path) -> Optional[dict[str, Any]]:
    if not audit_path.exists():
        return None
    return json.loads(audit_path.read_text())


class ModelRegistry:
    """Holds loaded PINN models, audit metrics, inverse summary, and prediction cache."""

    def __init__(self) -> None:
        self.models: dict[ModelName, nn.Module] = {}
        self.audit: Optional[dict[str, Any]] = None
        self.inverse_summary: Optional[dict[str, Any]] = None
        self.frame_cache = FrameCache(max_entries=128)

    def load(self) -> None:
        self.models["pytorch_pinn"] = _load_pytorch_pinn(OUTPUT_DIR / "temperature_pinn.pt")
        deepxde_net = _load_deepxde_pinn(OUTPUT_DIR / "deepxde_pinn.pt")
        if deepxde_net is not None:
            self.models["deepxde_pinn"] = deepxde_net
        inverse_net, inverse_summary = _load_inverse_pinn(OUTPUT_DIR / "inverse_pinn" / "inverse_pinn.pth")
        if inverse_net is not None:
            self.models["inverse_pinn"] = inverse_net
        self.inverse_summary = inverse_summary
        self.audit = _load_audit_report(OUTPUT_DIR / "physics_audit.json")
        self.frame_cache.clear()


registry = ModelRegistry()
rate_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("AEROTWIN_RATE_LIMIT_PER_MIN", "600")),
    window_sec=60.0,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(title="AeroTwin PINN Digital Twin API", version="1.2.0", lifespan=lifespan)


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, BaseException):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(_sanitize_json_value(exc.errors()))})

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.middleware("http")
async def enforce_rate_limit(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        client_host = request.client.host if request.client else "unknown"
        allowed, retry_after = rate_limiter.allow(client_host)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Slow down requests and retry shortly."},
                headers={"Retry-After": str(retry_after)},
            )
    return await call_next(request)


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return loaded model status, compute device, audit, and inverse-discovery metadata."""
    if not registry.models:
        registry.load()
    return {
        "status": "ok",
        "device": str(DEVICE),
        "playback_window_sec": PLAYBACK_WINDOW_SEC,
        "available_models": list(registry.models.keys()),
        "audit": registry.audit,
        "inverse_discovery": registry.inverse_summary,
    }


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    """Return the latest Mid-Project Physics Audit summary."""
    if registry.audit is None:
        registry.audit = _load_audit_report(OUTPUT_DIR / "physics_audit.json")
    if registry.audit is None:
        raise HTTPException(status_code=404, detail="physics_audit.json not found")
    return registry.audit


@app.get("/api/inverse-discovery")
def get_inverse_discovery() -> dict[str, Any]:
    """Return discovered thermal diffusivity, conductivity, and sensor probe metadata."""
    if registry.inverse_summary is None:
        _, registry.inverse_summary = _load_inverse_pinn(OUTPUT_DIR / "inverse_pinn" / "inverse_pinn.pth")
    if registry.inverse_summary is None:
        raise HTTPException(status_code=404, detail="inverse_pinn checkpoint not found")
    return registry.inverse_summary


@app.post("/api/predict-field", response_model=PredictFieldResponse)
def predict_field(payload: PredictFieldRequest) -> PredictFieldResponse:
    """Evaluate the selected trained PINN across all supplied blade mesh vertices."""
    if not registry.models:
        registry.load()

    model = registry.models.get(payload.model)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{payload.model}' is not loaded. Available: {list(registry.models.keys())}",
        )

    assert payload.time is not None and payload.time_sec is not None
    xyz = torch.tensor(payload.coords, dtype=torch.float32, device=DEVICE)

    cache_key = registry.frame_cache.make_key(payload.model, payload.time, xyz)
    t0 = pytime.perf_counter()
    cached_entry = registry.frame_cache.get(cache_key)
    if cached_entry is not None:
        temps, min_t, max_t, mean_t = cached_entry
        inference_ms = (pytime.perf_counter() - t0) * 1000.0
        return PredictFieldResponse(
            model_used=payload.model,
            time=float(payload.time),
            time_sec=float(payload.time_sec),
            vertex_count=len(temps),
            temperatures=temps,
            min_temp_k=min_t,
            max_temp_k=max_t,
            mean_temp_k=mean_t,
            inference_ms=round(inference_ms, 3),
            cached=True,
        )

    t_col = torch.full((xyz.shape[0], 1), float(payload.time), dtype=torch.float32, device=DEVICE)
    xyzt = torch.cat([xyz, t_col], dim=1)

    with torch.no_grad():
        temps_tensor = model(xyzt).squeeze(-1)
    if not torch.isfinite(temps_tensor).all():
        raise HTTPException(status_code=500, detail="Model produced non-finite temperature output")
    inference_ms = (pytime.perf_counter() - t0) * 1000.0

    temps = [float(v) for v in temps_tensor.cpu().tolist()]
    min_t = min(temps)
    max_t = max(temps)
    mean_t = sum(temps) / len(temps)
    registry.frame_cache.set(cache_key, (temps, min_t, max_t, mean_t))

    return PredictFieldResponse(
        model_used=payload.model,
        time=float(payload.time),
        time_sec=float(payload.time_sec),
        vertex_count=len(temps),
        temperatures=temps,
        min_temp_k=min_t,
        max_temp_k=max_t,
        mean_temp_k=mean_t,
        inference_ms=round(inference_ms, 3),
        cached=False,
    )


if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
