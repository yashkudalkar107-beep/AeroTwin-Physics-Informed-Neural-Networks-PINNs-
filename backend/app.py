"""FastAPI server exposing live PyTorch & DeepXDE PINN thermal inference for the 3D dashboard."""

from __future__ import annotations

import json
import os
import sys
import time as pytime
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("DDE_BACKEND", "pytorch")

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from scientific_ml.pinn_physics import AMPLITUDE_K, BASE_TEMP_K
from scientific_ml.train_pinn import PINN, train_forward_pinn

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "scientific_ml" / "outputs"
FRONTEND_DIR = REPO_ROOT / "frontend"
DEVICE = torch.device("cpu")

ModelName = Literal["pytorch_pinn", "deepxde_pinn"]


class PredictFieldRequest(BaseModel):
    """Batched spatial coordinates (x, y, z in [0, 1]) and normalized time t in [0, 1]."""

    coords: list[list[float]] = Field(..., min_length=1, max_length=100_000)
    time: float = Field(..., ge=0.0, le=1.0)
    model: ModelName = "pytorch_pinn"

    @field_validator("coords")
    @classmethod
    def _validate_coords(cls, value: list[list[float]]) -> list[list[float]]:
        for row in value:
            if len(row) != 3:
                raise ValueError("Each coordinate row must contain exactly 3 values [x, y, z]")
        return value


class PredictFieldResponse(BaseModel):
    """Predicted Kelvin temperatures and inference telemetry for the requested mesh vertices."""

    model_used: ModelName
    time: float
    vertex_count: int
    temperatures: list[float]
    min_temp_k: float
    max_temp_k: float
    mean_temp_k: float
    inference_ms: float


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


def _load_deepxde_pinn(ckpt_path: Path) -> nn.Module | None:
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


def _load_audit_report(audit_path: Path) -> dict[str, Any] | None:
    if not audit_path.exists():
        return None
    return json.loads(audit_path.read_text())


class ModelRegistry:
    """Holds loaded PINN models and audit metadata for request serving."""

    def __init__(self) -> None:
        self.models: dict[ModelName, nn.Module] = {}
        self.audit: dict[str, Any] | None = None

    def load(self) -> None:
        self.models["pytorch_pinn"] = _load_pytorch_pinn(OUTPUT_DIR / "temperature_pinn.pt")
        deepxde_net = _load_deepxde_pinn(OUTPUT_DIR / "deepxde_pinn.pt")
        if deepxde_net is not None:
            self.models["deepxde_pinn"] = deepxde_net
        self.audit = _load_audit_report(OUTPUT_DIR / "physics_audit.json")


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(title="AeroTwin PINN Digital Twin API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return loaded model status, compute device, and cached physics audit metrics."""
    if not registry.models:
        registry.load()
    return {
        "status": "ok",
        "device": str(DEVICE),
        "available_models": list(registry.models.keys()),
        "audit": registry.audit,
    }


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    """Return the latest Mid-Project Physics Audit summary."""
    if registry.audit is None:
        registry.audit = _load_audit_report(OUTPUT_DIR / "physics_audit.json")
    if registry.audit is None:
        raise HTTPException(status_code=404, detail="physics_audit.json not found")
    return registry.audit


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

    xyz = torch.tensor(payload.coords, dtype=torch.float32, device=DEVICE).clamp(0.0, 1.0)
    t_col = torch.full((xyz.shape[0], 1), float(payload.time), dtype=torch.float32, device=DEVICE)
    xyzt = torch.cat([xyz, t_col], dim=1)

    t0 = pytime.perf_counter()
    with torch.no_grad():
        temps_tensor = model(xyzt).squeeze(-1)
    inference_ms = (pytime.perf_counter() - t0) * 1000.0

    temps = [float(v) for v in temps_tensor.cpu().tolist()]
    return PredictFieldResponse(
        model_used=payload.model,
        time=float(payload.time),
        vertex_count=len(temps),
        temperatures=temps,
        min_temp_k=min(temps),
        max_temp_k=max(temps),
        mean_temp_k=sum(temps) / len(temps),
        inference_ms=round(inference_ms, 3),
    )


if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
