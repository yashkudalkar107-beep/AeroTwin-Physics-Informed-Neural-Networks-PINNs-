import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { BLADE_CATALOG, TurbineBladeScene } from "./blade3d.js";

const h = React.createElement;
const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
const WINDOW_SEC = 10.0;

const MODEL_LABELS = {
  pytorch_pinn: "PyTorch PINN (Autograd + L-BFGS)",
  deepxde_pinn: "DeepXDE PINN (PyTorch backend)",
  inverse_pinn: "Inverse PINN (Discovered α)",
};

const SHORT_MODEL_LABELS = {
  pytorch_pinn: "PyTorch PINN",
  deepxde_pinn: "DeepXDE PINN",
  inverse_pinn: "Inverse PINN",
};

function App() {
  const [bladeType, setBladeType] = useState(BLADE_CATALOG[0].id);
  const [timeSec, setTimeSec] = useState(0.0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1.0);
  const [wireframe, setWireframe] = useState(false);
  const [showSensors, setShowSensors] = useState(false);
  const [selectedModel, setSelectedModel] = useState("pytorch_pinn");
  const [availableModels, setAvailableModels] = useState(["pytorch_pinn"]);
  const [telemetry, setTelemetry] = useState(null);
  const [hoverProbe, setHoverProbe] = useState(null);
  const [audit, setAudit] = useState(null);
  const [inverseInfo, setInverseInfo] = useState(null);
  const [status, setStatus] = useState({ state: "loading", message: "Connecting to PINN backend..." });
  const mountRef = useRef(null);
  const sceneRef = useRef(null);

  useEffect(() => {
    if (mountRef.current && !sceneRef.current) {
      sceneRef.current = new TurbineBladeScene(mountRef.current, bladeType, {
        onHover: setHoverProbe,
      });
    } else if (sceneRef.current) {
      sceneRef.current.setOnHover(setHoverProbe);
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
        if (data.inverse_discovery) {
          setInverseInfo(data.inverse_discovery);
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
    if (!isPlaying) return undefined;
    const stepSec = 0.2 * playbackSpeed;
    const timer = window.setInterval(() => {
      setTimeSec((prev) => {
        const next = prev + stepSec;
        return next > WINDOW_SEC ? 0.0 : Number(next.toFixed(2));
      });
    }, 150);
    return () => window.clearInterval(timer);
  }, [isPlaying, playbackSpeed]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    scene.setBladeType(bladeType);
    scene.setSensorMarkers(inverseInfo?.sensor_locations || [], showSensors);

    let active = true;
    scene
      .updateThermalField(timeSec, { model: selectedModel, apiBase: API_BASE, windowSec: WINDOW_SEC })
      .then((payload) => {
        if (!active || !payload) return;
        setTelemetry(payload);
        const label = SHORT_MODEL_LABELS[payload.model_used] || payload.model_used;
        const timing = payload.client_cached
          ? "cached 0 ms"
          : `${payload.inference_ms.toFixed(2)} ms${payload.cached ? " • server cache" : ""}`;
        setStatus({
          state: "ok",
          message: `Live ${label} (${timing})`,
        });
      })
      .catch((err) => {
        if (!active || err.name === "AbortError") return;
        setStatus({ state: "error", message: err.message });
      });
    return () => {
      active = false;
    };
  }, [bladeType, timeSec, selectedModel]);

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.material.wireframe = wireframe;
    }
  }, [wireframe]);

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.setSensorMarkers(inverseInfo?.sensor_locations || [], showSensors);
    }
  }, [inverseInfo, showSensors]);

  const activeAuditKey = selectedModel === "deepxde_pinn" ? "DeepXDE PINN" : "PyTorch PINN";
  const activeAudit = selectedModel === "inverse_pinn" ? null : audit?.models?.[activeAuditKey];
  const activeBladeMeta = BLADE_CATALOG.find((b) => b.id === bladeType) || BLADE_CATALOG[0];
  const timeNorm = timeSec / WINDOW_SEC;
  const tooltipStyle = hoverProbe
    ? {
        left: `${Math.min(Math.max(12, hoverProbe.screenX + 16), Math.max(12, hoverProbe.viewportW - 190))}px`,
        top: `${Math.min(Math.max(12, hoverProbe.screenY - 16), Math.max(12, hoverProbe.viewportH - 76))}px`,
      }
    : null;

  return h(
    "div",
    { className: "shell" },
    h(
      "header",
      { className: "header" },
      h("h1", null, "AeroTwin — 3D Turbine Blade Digital Twin"),
      h("span", { className: "badge" }, "Live PINN • Multi-Blade 3D")
    ),
    h(
      "main",
      { className: "main" },
      h(
        "div",
        { className: "viewport", ref: mountRef },
        hoverProbe &&
          h(
            "div",
            { className: "hover-tooltip", style: tooltipStyle },
            h("div", { className: "hover-temp" }, `${hoverProbe.tempK.toFixed(1)} K (${hoverProbe.tempC.toFixed(1)} °C)`),
            h(
              "div",
              { className: "hover-coords" },
              `x=${hoverProbe.coords[0].toFixed(2)}, y=${hoverProbe.coords[1].toFixed(2)}, z=${hoverProbe.coords[2].toFixed(2)}`
            )
          )
      ),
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
          h("label", null, "Turbine Blade Geometry"),
          h(
            "select",
            {
              className: "select",
              value: bladeType,
              onChange: (e) => setBladeType(e.target.value),
            },
            BLADE_CATALOG.map((blade) =>
              h("option", { key: blade.id, value: blade.id }, blade.name)
            )
          ),
          h("div", { className: "hint-text" }, activeBladeMeta.subtitle)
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
              h("option", { key: m, value: m }, MODEL_LABELS[m] || m)
            )
          )
        ),
        h(
          "div",
          { className: "card" },
          h(
            "label",
            null,
            `Time-Series Playback: ${timeSec.toFixed(1)} s / ${WINDOW_SEC.toFixed(0)} s (t* = ${timeNorm.toFixed(2)})`
          ),
          h("input", {
            type: "range",
            min: 0,
            max: WINDOW_SEC,
            step: 0.1,
            value: timeSec,
            onChange: (e) => setTimeSec(Number(e.target.value)),
          }),
          h(
            "div",
            { className: "playback-row" },
            h(
              "button",
              {
                type: "button",
                className: `btn ${isPlaying ? "btn-active" : ""}`,
                onClick: () => setIsPlaying((p) => !p),
              },
              isPlaying ? "Pause" : "Play"
            ),
            h(
              "button",
              {
                type: "button",
                className: "btn",
                onClick: () => {
                  setIsPlaying(false);
                  setTimeSec(0.0);
                },
              },
              "Reset"
            ),
            h(
              "select",
              {
                className: "select speed-select",
                value: playbackSpeed,
                onChange: (e) => setPlaybackSpeed(Number(e.target.value)),
              },
              [0.5, 1.0, 2.0].map((spd) =>
                h("option", { key: spd, value: spd }, `${spd}×`)
              )
            )
          )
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
          ),
          inverseInfo?.sensor_locations?.length > 0 &&
            h(
              "label",
              { style: { display: "flex", gap: "8px", marginTop: "4px", cursor: "pointer" } },
              h("input", {
                type: "checkbox",
                checked: showSensors,
                onChange: (e) => setShowSensors(e.target.checked),
              }),
              `Show Sensor Probes (${inverseInfo.sensor_locations.length})`
            )
        ),
        inverseInfo &&
          h(
            "div",
            { className: "card" },
            h("label", null, "Week 3: Inverse Parameter Discovery"),
            h(
              "div",
              { className: "metrics-grid" },
              h("span", null, `Discovered α: ${inverseInfo.estimated_alpha}`),
              h("span", null, `True α: ${inverseInfo.true_alpha}`),
              h("span", null, `α Rel Error: ${inverseInfo.alpha_relative_error_pct}%`),
              h("span", null, `Val MAE: ${inverseInfo.validation_mae_k} K`),
              h("span", null, `k (est): ${inverseInfo.estimated_conductivity_w_mk} W/mK`),
              h("span", null, `k (ref): ${inverseInfo.reference_conductivity_w_mk} W/mK`)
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
