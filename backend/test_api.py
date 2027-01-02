"""Tests for the AeroTwin FastAPI PINN inference backend and frontend asset serving."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend import app as app_module
from backend.app import app

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_serves_frontend_and_static_assets() -> None:
    app_module.rate_limiter.reset()
    with TestClient(app) as client:
        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "AeroTwin" in index_res.text

        blade_js = client.get("/js/blade3d.js")
        assert blade_js.status_code == 200
        assert "/api/predict-field" in blade_js.text
        assert "_frameCache" in blade_js.text
        assert "BLADE_CATALOG" in blade_js.text
        for blade_id in ("hp_turbine", "turbofan_wide", "rotor_stage", "wind_slender"):
            assert blade_id in blade_js.text
        assert "Raycaster" in blade_js.text
        assert "getBarycoord" in blade_js.text
        assert "Math.sin(Math.PI * x)" not in blade_js.text

        app_js = client.get("/js/app.js")
        assert app_js.status_code == 200
        assert "/api/health" in app_js.text
        assert "WINDOW_SEC = 10.0" in app_js.text
        assert "BLADE_CATALOG" in app_js.text
        assert "hover-tooltip" in app_js.text


def test_health_and_restricted_cors() -> None:
    app_module.rate_limiter.reset()
    with TestClient(app) as client:
        res = client.get("/api/health", headers={"Origin": "http://localhost:8000"})
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://localhost:8000"

        blocked = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
        assert blocked.status_code == 200
        assert "access-control-allow-origin" not in blocked.headers

        body = res.json()
        assert body["status"] == "ok"
        assert body["playback_window_sec"] == 10.0
        assert "pytorch_pinn" in body["available_models"]
        assert body["audit"] is not None


def test_predict_field_cooling_and_server_frame_cache() -> None:
    app_module.rate_limiter.reset()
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
        assert d0["cached"] is False
        assert d0["vertex_count"] == len(coords)
        assert d0["model_used"] == "pytorch_pinn"
        assert d0["time_sec"] == 0.0
        assert 700.0 < d0["temperatures"][0] < 850.0
        assert d0["temperatures"][0] > d0["temperatures"][3] + 300.0
        assert 250.0 < d0["temperatures"][3] < 400.0

        # Identical second request should hit the backend frame cache.
        res_t0_cached = client.post("/api/predict-field", json={"coords": coords, "time": 0.0, "model": "pytorch_pinn"})
        assert res_t0_cached.status_code == 200
        d0_cached = res_t0_cached.json()
        assert d0_cached["cached"] is True
        assert d0_cached["temperatures"] == d0["temperatures"]

        # 10-second window mapping: time_sec=10.0 maps to normalized time=1.0
        res_t10 = client.post("/api/predict-field", json={"coords": coords, "time_sec": 10.0, "model": "pytorch_pinn"})
        assert res_t10.status_code == 200
        d10 = res_t10.json()
        assert d10["time"] == 1.0
        assert d10["time_sec"] == 10.0
        assert d10["mean_temp_k"] < d0["mean_temp_k"]


def test_predict_field_rejects_nan_inf_and_out_of_bounds_coords() -> None:
    app_module.rate_limiter.reset()
    with TestClient(app) as client:
        nan_res = client.post(
            "/api/predict-field",
            content='{"coords": [[NaN, 0.5, 0.5]], "time": 0.5}',
            headers={"Content-Type": "application/json"},
        )
        assert nan_res.status_code == 422

        inf_res = client.post(
            "/api/predict-field",
            content='{"coords": [[Infinity, 0.5, 0.5]], "time": 0.5}',
            headers={"Content-Type": "application/json"},
        )
        assert inf_res.status_code == 422

        oob_res = client.post("/api/predict-field", json={"coords": [[1.5, 0.5, 0.5]], "time": 0.5})
        assert oob_res.status_code == 422

        neg_res = client.post("/api/predict-field", json={"coords": [[-0.1, 0.5, 0.5]], "time": 0.5})
        assert neg_res.status_code == 422

        bad_coord = client.post("/api/predict-field", json={"coords": [[0.5, 0.5]], "time": 0.25})
        assert bad_coord.status_code == 422

        bad_time = client.post("/api/predict-field", json={"coords": [[0.5, 0.5, 0.5]], "time": 1.5})
        assert bad_time.status_code == 422

        bad_window = client.post("/api/predict-field", json={"coords": [[0.5, 0.5, 0.5]], "time_sec": 12.0})
        assert bad_window.status_code == 422


def test_rate_limiter_enforces_429_and_recovers(monkeypatch) -> None:
    monkeypatch.setattr(app_module.rate_limiter, "max_requests", 3)
    app_module.rate_limiter.reset()
    try:
        with TestClient(app) as client:
            for _ in range(3):
                assert client.get("/api/health").status_code == 200
            limited = client.get("/api/health")
            assert limited.status_code == 429
            assert "Retry-After" in limited.headers
    finally:
        app_module.rate_limiter.reset()


def test_predict_field_supports_deepxde_and_inverse() -> None:
    app_module.rate_limiter.reset()
    coords = [[0.5, 0.5, 0.5], [0.3, 0.4, 0.6]]
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        if "deepxde_pinn" in health["available_models"]:
            res = client.post("/api/predict-field", json={"coords": coords, "time": 0.25, "model": "deepxde_pinn"})
            assert res.status_code == 200
            assert res.json()["model_used"] == "deepxde_pinn"

        if "inverse_pinn" in health["available_models"]:
            res_inv = client.post("/api/predict-field", json={"coords": coords, "time_sec": 5.0, "model": "inverse_pinn"})
            assert res_inv.status_code == 200
            assert res_inv.json()["model_used"] == "inverse_pinn"
            disc = client.get("/api/inverse-discovery")
            assert disc.status_code == 200
            assert abs(disc.json()["estimated_alpha"] - 0.01) / 0.01 < 0.05


def test_predict_field_rejects_conflicting_time_values() -> None:
    app_module.rate_limiter.reset()

    with TestClient(app) as client:
        valid = client.post(
            "/api/predict-field",
            json={
                "coords": [[0.5, 0.5, 0.5]],
                "time": 0.5,
                "time_sec": 5.0,
            },
        )
        assert valid.status_code == 200

        invalid = client.post(
            "/api/predict-field",
            json={
                "coords": [[0.5, 0.5, 0.5]],
                "time": 0.2,
                "time_sec": 8.0,
            },
        )
        assert invalid.status_code == 422
