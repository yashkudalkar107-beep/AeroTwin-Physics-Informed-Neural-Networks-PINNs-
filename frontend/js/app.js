import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { TurbineBladeScene } from "./blade3d.js";

const h = React.createElement;
const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

function App() {
  const [timeSec, setTimeSec] = useState(0.0);
  const [wireframe, setWireframe] = useState(false);
  const [selectedModel, setSelectedModel] = useState("pytorch_pinn");
  const [availableModels, setAvailableModels] = useState(["pytorch_pinn"]);
  const [telemetry, setTelemetry] = useState(null);
  const [audit, setAudit] = useState(null);
  const [status, setStatus] = useState({ state: "loading", message: "Connecting to PINN backend..." });
  const mountRef = useRef(null);
  const sceneRef = useRef(null);

  useEffect(() => {
    if (mountRef.current && !sceneRef.current) {
      sceneRef.current = new TurbineBladeScene(mountRef.current);
    }
    let cancelled = false;
    fetch(`${API_BASE}/api/health`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data) => {
        if (cancelled) return;
        if (Array.isArray(data.available_models) && data.available_models.length > 0) {
          setAvailableModels(data.available_models);
        }
        if (data.audit) {
          setAudit(data.audit);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setStatus({
            state: "error",
            message: `Backend unreachable (${err.message}). Start uvicorn backend.app:app`,
          });
        }
      });

    return () => {
      cancelled = true;
      sceneRef.current?.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    let active = true;
    scene
      .updateThermalField(timeSec, { model: selectedModel, apiBase: API_BASE })
      .then((payload) => {
        if (!active || !payload) return;
        setTelemetry(payload);
        setStatus({
          state: "ok",
          message: `Live ${payload.model_used === "deepxde_pinn" ? "DeepXDE PINN" : "PyTorch PINN"} (${payload.inference_ms.toFixed(2)} ms)`,
        });
      })
      .catch((err) => {
        if (!active || err.name === "AbortError") return;
        setStatus({ state: "error", message: err.message });
      });
    return () => {
      active = false;
    };
  }, [timeSec, selectedModel]);

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.material.wireframe = wireframe;
    }
  }, [wireframe]);

  const activeAuditKey = selectedModel === "deepxde_pinn" ? "DeepXDE PINN" : "PyTorch PINN";
  const activeAudit = audit?.models?.[activeAuditKey];

  return h(
    "div",
    { className: "shell" },
    h(
      "header",
      { className: "header" },
      h("h1", null, "AeroTwin — 3D Turbine Blade Digital Twin"),
      h("span", { className: "badge" }, "Live PINN • React + Three.js")
    ),
    h(
      "main",
      { className: "main" },
      h("div", { className: "viewport", ref: mountRef }),
      h(
        "aside",
        { className: "sidebar" },
        h(
          "div",
          { className: `card status-card status-${status.state}` },
          h("label", null, "Inference Backend"),
          h("div", { className: "status-text" }, status.message)
        ),
        h(
          "div",
          { className: "card" },
          h("label", null, "PINN Solver"),
          h(
            "select",
            {
              className: "select",
              value: selectedModel,
              onChange: (e) => setSelectedModel(e.target.value),
            },
            availableModels.map((m) =>
              h(
                "option",
                { key: m, value: m },
                m === "deepxde_pinn" ? "DeepXDE PINN (PyTorch backend)" : "PyTorch PINN (Autograd + L-BFGS)"
              )
            )
          )
        ),
        h(
          "div",
          { className: "card" },
          h("label", null, `Time t = ${timeSec.toFixed(2)} (normalized)`),
          h("input", {
            type: "range",
            min: 0,
            max: 1,
            step: 0.02,
            value: timeSec,
            onChange: (e) => setTimeSec(Number(e.target.value)),
          })
        ),
        h(
          "div",
          { className: "card" },
          h("label", null, "Thermal Colorbar (300 K - 800 K)"),
          h("div", { className: "legend" }),
          telemetry &&
            h(
              "div",
              { className: "metrics-grid" },
              h("span", null, `Min: ${telemetry.min_temp_k.toFixed(1)} K`),
              h("span", null, `Mean: ${telemetry.mean_temp_k.toFixed(1)} K`),
              h("span", null, `Max: ${telemetry.max_temp_k.toFixed(1)} K`),
              h("span", null, `Vertices: ${telemetry.vertex_count}`)
            ),
          h(
            "label",
            { style: { display: "flex", gap: "8px", marginTop: "8px", cursor: "pointer" } },
            h("input", { type: "checkbox", checked: wireframe, onChange: (e) => setWireframe(e.target.checked) }),
            "Wireframe Mesh"
          )
        ),
        activeAudit &&
          h(
            "div",
            { className: "card" },
            h("label", null, "Mid-Review Physics Audit (Sobol Held-Out)"),
            h(
              "div",
              { className: "metrics-grid" },
              h("span", null, `MAE: ${activeAudit.interior_temp_mae_k.toFixed(4)} K`),
              h("span", null, `PDE RMS: ${activeAudit.interior_pde_rms.toFixed(4)}`),
              h("span", null, `R²: ${activeAudit.interior_r2.toFixed(5)}`),
              audit?.pde_rms_reduction_vs_mlp &&
                h("span", null, `vs MLP: ${audit.pde_rms_reduction_vs_mlp}× lower PDE`)
            )
          )
      )
    )
  );
}

createRoot(document.getElementById("root")).render(h(App));
