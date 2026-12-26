"""FastAPI endpoint for trained PINN mesh-vertex temperature inference."""
from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from scientific_ml.pinn_inference import PINNInference

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "outputs" / "hard_condition_experiment" / "hard_seed_73_bundle.pt"
TEMPERATURE_COLOR_SCALE_K = (300.0, 800.0)
CHECKPOINT_PATH = Path(os.environ.get("AEROTWIN_PINN_CHECKPOINT", DEFAULT_CHECKPOINT))
app = FastAPI(title="AeroTwin PINN inference", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"], allow_methods=["GET", "POST"], allow_headers=["*"])
_inference: PINNInference | None = None
_lock = Lock()


class PredictionRequest(BaseModel):
    vertices_xyz: list[list[float]] = Field(min_length=1)
    time: float = Field(ge=0.0, le=1.0)


def get_inference() -> PINNInference:
    global _inference
    with _lock:
        if _inference is None:
            try:
                _inference = PINNInference(CHECKPOINT_PATH)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=503, detail=f"Invalid trained PINN checkpoint: {exc}") from exc
    return _inference


@app.get("/health")
def health() -> dict[str, str]:
    if not CHECKPOINT_PATH.is_file():
        return {"status": "checkpoint_missing", "checkpoint": str(CHECKPOINT_PATH), "model_type": "unavailable"}
    try:
        inference = get_inference()
        return {"status": "ready", "checkpoint": str(CHECKPOINT_PATH), "model_type": inference.metadata["model_type"]}
    except HTTPException:
        return {"status": "checkpoint_invalid", "checkpoint": str(CHECKPOINT_PATH), "model_type": "unavailable"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        result = get_inference().predict(request.vertices_xyz, request.time)
        result["color_scale_k"] = list(TEMPERATURE_COLOR_SCALE_K)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FloatingPointError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
