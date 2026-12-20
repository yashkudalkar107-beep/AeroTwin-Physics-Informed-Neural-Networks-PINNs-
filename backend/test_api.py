"""Tests for the AeroTwin FastAPI PINN inference backend and frontend asset serving."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_serves_frontend_and_static_assets() -> None:
    with TestClient(app) as client:
        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "AeroTwin" in index_res.text

        blade_js = client.get("/js/blade3d.js")
        assert blade_js.status_code == 200
        assert "/api/predict-field" in blade_js.text
        assert "Math.sin(Math.PI * x)" not in blade_js.text

        app_js = client.get("/js/app.js")
        assert app_js.status_code == 200
        assert "/api/health" in app_js.text


def test_health_reports_loaded_pinn_models() -> None:
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert "pytorch_pinn" in body["available_models"]
        assert body["audit"] is not None


def test_predict_field_returns_physically_consistent_cooling() -> None:
    # Representative 3D mesh coordinates spanning interior and near-boundary points
    coords = [
        [0.5, 0.5, 0.5],
        [0.25, 0.5, 0.5],
        [0.75, 0.5, 0.5],
        [0.0, 0.5, 0.5],
        [1.0, 0.5, 0.5],
    ]
    with TestClient(app) as client:
        res_t0 = client.post("/api/predict-field", json={"coords": coords, "time": 0.0, "model": "pytorch_pinn"})
        assert res_t0.status_code == 200
        d0 = res_t0.json()
        assert d0["vertex_count"] == len(coords)
        assert d0["model_used"] == "pytorch_pinn"
        assert 780.0 < d0["temperatures"][0] < 820.0
        assert 290.0 < d0["temperatures"][3] < 315.0

        res_t1 = client.post("/api/predict-field", json={"coords": coords, "time": 1.0, "model": "pytorch_pinn"})
        assert res_t1.status_code == 200
        d1 = res_t1.json()
        assert d1["mean_temp_k"] < d0["mean_temp_k"]


def test_predict_field_supports_deepxde_and_rejects_invalid_payloads() -> None:
    coords = [[0.5, 0.5, 0.5], [0.3, 0.4, 0.6]]
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        if "deepxde_pinn" in health["available_models"]:
            res = client.post("/api/predict-field", json={"coords": coords, "time": 0.25, "model": "deepxde_pinn"})
            assert res.status_code == 200
            assert res.json()["model_used"] == "deepxde_pinn"

        bad_coord = client.post("/api/predict-field", json={"coords": [[0.5, 0.5]], "time": 0.25})
        assert bad_coord.status_code == 422

        bad_time = client.post("/api/predict-field", json={"coords": coords, "time": 1.5})
        assert bad_time.status_code == 422
