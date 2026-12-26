import React, { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { TurbineBladeScene } from "./blade3d.js";

const h = React.createElement;
const API = "http://127.0.0.1:8001";
const DEFAULTS = { x: "0.500", y: "0.500", z: "0.500", t: "0.000" };
const INPUTS = [
  ["x", "X coordinate", "x"],
  ["y", "Y coordinate", "y"],
  ["z", "Z coordinate", "z"],
  ["t", "Normalized time", "t"],
];

async function postPrediction(vertices, time, signal) {
  const response = await fetch(`${API}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ vertices_xyz: vertices, time }),
    signal,
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || `Prediction API returned ${response.status}`);
  return body;
}

function StatusPill({ state, children }) {
  return h("span", { className: `status-pill status-${state}` }, h("i", { "aria-hidden": true }), children);
}

function Histogram({ values }) {
  const bins = 14;
  const counts = Array(bins).fill(0);
  if (values?.length) {
    for (const value of values) {
      const index = Math.max(0, Math.min(bins - 1, Math.floor(((value - 300) / 500) * bins)));
      counts[index] += 1;
    }
  }
  const peak = Math.max(1, ...counts);
  return h("div", { className: "histogram-wrap" },
    h("div", { className: "histogram", role: "img", "aria-label": "Temperature distribution of current mesh PINN predictions" },
      ...counts.map((count, i) => h("span", {
        className: "histogram-bar",
        key: i,
        title: `${(300 + i * 500 / bins).toFixed(0)}–${(300 + (i + 1) * 500 / bins).toFixed(0)} K: ${count} vertices`,
        style: { height: `${Math.max(count ? 4 : 0, count / peak * 100)}%` },
      }))),
    h("div", { className: "histogram-axis" }, h("span", null, "300 K"), h("span", null, "500 K"), h("span", null, "800 K")),
    h("p", { className: "muted small" }, values?.length ? `Distribution from ${values.length} trained-model mesh predictions` : "Waiting for current mesh predictions"),
  );
}

function App() {
  const [form, setForm] = useState(DEFAULTS);
  const [time, setTime] = useState(0);
  const [wireframe, setWireframe] = useState(false);
  const [heatmapEnabled, setHeatmapEnabled] = useState(true);
  const [apiStatus, setApiStatus] = useState("checking");
  const [meshStats, setMeshStats] = useState(null);
  const [meshTemperatures, setMeshTemperatures] = useState(null);
  const [meshLoading, setMeshLoading] = useState(false);
  const [meshError, setMeshError] = useState("");
  const [pointResult, setPointResult] = useState(null);
  const [pointLoading, setPointLoading] = useState(false);
  const [pointError, setPointError] = useState("");
  const [validationError, setValidationError] = useState("");
  const [requestSerial, setRequestSerial] = useState(0);
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const meshRequest = useRef(null);
  const pointRequestSerial = useRef(0);
  const timeRef = useRef(time);

  useEffect(() => { timeRef.current = time; }, [time]);

  const runPointPrediction = useCallback(async (coords, selectedTime) => {
    const serial = ++pointRequestSerial.current;
    setPointLoading(true);
    setPointError("");
    try {
      const result = await postPrediction([[coords.x, coords.y, coords.z]], selectedTime);
      if (serial === pointRequestSerial.current) setPointResult({ coordinates: coords, time: selectedTime, temperature: result.temperatures_k[0] });
    } catch (err) {
      if (serial === pointRequestSerial.current && err.name !== "AbortError") setPointError(err.message || "Point prediction unavailable");
    } finally {
      if (serial === pointRequestSerial.current) setPointLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        const response = await fetch(`${API}/health`);
        const body = await response.json();
        if (active) setApiStatus(response.ok && body.status === "ready" && body.model_type === "hard_condition" ? "connected" : "unavailable");
      } catch {
        if (active) setApiStatus("unavailable");
      }
    };
    check();
    const timer = window.setInterval(check, 15000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  useEffect(() => {
    const scene = new TurbineBladeScene(mountRef.current);
    sceneRef.current = scene;
    scene.setWireframeEnabled(wireframe);
    scene.setProbeHandler(({ x, y, z }) => {
      const coords = { x: x.toFixed(3), y: y.toFixed(3), z: z.toFixed(3) };
      setForm((old) => ({ ...old, ...coords }));
      setValidationError("");
      runPointPrediction({ x, y, z }, timeRef.current);
    });
    return () => { scene.dispose(); sceneRef.current = null; };
  }, [runPointPrediction]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return undefined;
    meshRequest.current?.abort();
    const controller = new AbortController();
    meshRequest.current = controller;
    setMeshLoading(true);
    setMeshError("");
    setMeshStats(null);
    setMeshTemperatures(null);
    scene.setHeatmapEnabled(false);
    postPrediction(scene.getModelCoordinates(), time, controller.signal).then((body) => {
      scene.updateThermalField(body.temperatures_k, body.color_scale_k[0], body.color_scale_k[1]);
      setMeshTemperatures(body.temperatures_k);
      setMeshStats(body.statistics);
    }).catch((err) => {
      if (err.name !== "AbortError") setMeshError(err.message || "Mesh prediction unavailable");
    }).finally(() => {
      if (!controller.signal.aborted) setMeshLoading(false);
    });
    return () => controller.abort();
  }, [time, requestSerial]);

  useEffect(() => {
    sceneRef.current?.setWireframeEnabled(wireframe);
  }, [wireframe]);

  useEffect(() => {
    sceneRef.current?.setHeatmapEnabled(heatmapEnabled && !meshLoading && !meshError && Boolean(meshStats));
  }, [heatmapEnabled, meshLoading, meshError, meshStats]);

  const updateField = (key, raw) => {
    setForm((old) => ({ ...old, [key]: raw }));
    setValidationError("");
    if (key === "t" && raw !== "") {
      const value = Number(raw);
      if (Number.isFinite(value) && value >= 0 && value <= 1) setTime(value);
    }
  };
  const runManualPrediction = () => {
    const values = Object.fromEntries(Object.keys(DEFAULTS).map((key) => [key, Number(form[key])]));
    const invalid = Object.keys(DEFAULTS).find((key) => form[key].trim() === "" || !Number.isFinite(values[key]) || values[key] < 0 || values[key] > 1);
    if (invalid) { setValidationError(`${invalid.toUpperCase()} must be a number from 0 to 1.`); return; }
    setValidationError("");
    sceneRef.current?.clearProbe();
    setTime(values.t);
    runPointPrediction({ x: values.x, y: values.y, z: values.z }, values.t);
    setRequestSerial((n) => n + 1);
  };
  const reset = () => {
    sceneRef.current?.clearProbe();
    setForm(DEFAULTS); setTime(0); setPointResult(null); setPointError(""); setValidationError(""); setRequestSerial((n) => n + 1);
  };

  return h("div", { className: "dashboard" },
    h("header", { className: "topbar" },
      h("div", { className: "brand-block" }, h("div", { className: "brand-mark" }, "AT"), h("div", null,
        h("h1", null, "AeroTwin"), h("p", null, "Physics-Informed Neural Network Digital Twin"))),
      h("div", { className: "top-status" },
        h(StatusPill, { state: "connected" }, "Digital Twin"),
        h(StatusPill, { state: apiStatus }, apiStatus === "connected" ? "Inference API online" : apiStatus === "checking" ? "Checking API" : "API unavailable"),
        h(StatusPill, { state: apiStatus === "connected" ? "connected" : "idle" }, apiStatus === "connected" ? "Hard PINN · seed 73" : "PINN status unknown"))),
    h("main", { className: "dashboard-main" },
      h("section", { className: "panel input-panel" },
        h("div", { className: "panel-heading" }, h("div", null, h("span", { className: "eyebrow" }, "MODEL QUERY"), h("h2", null, "Simulation inputs")), h("span", { className: "step-index" }, "01")),
        h("p", { className: "panel-intro" }, "Normalized coordinates and time · unit interval [0, 1]"),
        ...INPUTS.map(([key, label, symbol]) => h("div", { className: "input-control", key },
          h("div", { className: "input-label-row" }, h("label", { htmlFor: `field-${key}` }, `${symbol} · ${label}`),
            h("input", { id: `field-${key}`, className: "number-input", type: "number", min: 0, max: 1, step: 0.001, value: form[key], onChange: (e) => updateField(key, e.target.value), "aria-label": `${label}, normalized from zero to one` })),
          h("input", { type: "range", min: 0, max: 1, step: 0.001, value: Number(form[key]) || 0, onChange: (e) => updateField(key, e.target.value), "aria-label": `${label} slider` }))),
        validationError && h("p", { className: "inline-error", role: "alert" }, validationError),
        h("div", { className: "button-row" },
          h("button", { className: "primary-button", onClick: runManualPrediction, disabled: pointLoading || apiStatus !== "connected" }, pointLoading ? h("span", { className: "spinner" }) : "Run Prediction"),
          h("button", { className: "secondary-button", onClick: reset }, "Reset Inputs")),
        h("div", { className: `request-state ${pointError ? "error-text" : ""}`, role: pointError ? "alert" : "status" }, pointLoading ? "Running trained PINN inference…" : pointError || (pointResult ? "Point prediction complete" : "Ready for a model query")),
        h("div", { className: "input-note" }, "Coordinates are normalized model inputs, not physical distances or operating parameters.")),

      h("section", { className: "panel viewport-panel" },
        h("div", { className: "viewport-toolbar" }, h("div", null, h("span", { className: "eyebrow" }, "LIVE FIELD"), h("h2", null, "Turbine blade thermal map")),
          h("div", { className: "scene-actions" },
            h("label", { className: "toggle-label" }, h("input", { type: "checkbox", checked: heatmapEnabled, onChange: (e) => setHeatmapEnabled(e.target.checked) }), "Heatmap"),
            h("label", { className: "toggle-label" }, h("input", { type: "checkbox", checked: wireframe, onChange: (e) => setWireframe(e.target.checked) }), "Wireframe"))),
        h("div", { className: "scene-stage", ref: mountRef },
          meshLoading && h("div", { className: "scene-loading" }, h("span", { className: "spinner" }), "Updating mesh predictions"),
          meshError && h("div", { className: "scene-error", role: "alert" }, meshError),
          h("div", { className: "scene-overlay" }, "NORMALIZED 3D DOMAIN  ·  α = 0.01")),
        h("div", { className: "scene-footer" }, h("span", null, "864 model-evaluated vertices"), h("span", null, "Fixed scale 300–800 K"), h("span", null, `t = ${time.toFixed(3)}`))),

      h("section", { className: "panel output-panel" },
        h("div", { className: "panel-heading" }, h("div", null, h("span", { className: "eyebrow" }, "INFERENCE"), h("h2", null, "Prediction output")), h("span", { className: "step-index" }, "02")),
        h("div", { className: "selected-reading" }, h("span", { className: "muted" }, "Selected-point temperature"), h("strong", null, pointResult ? `${pointResult.temperature.toFixed(3)} K` : "— K"), h("span", { className: "muted small" }, pointResult ? `t = ${pointResult.time.toFixed(3)}` : "Run a query or click the blade")),
        pointResult && h("div", { className: "coordinate-readout" }, ...["x", "y", "z", "t"].map((key) => h("div", { key }, h("span", null, key.toUpperCase()), h("b", null, (key === "t" ? pointResult.time : pointResult.coordinates[key]).toFixed(3))))),
        h("div", { className: "output-divider" }),
        h("span", { className: "eyebrow" }, "CURRENT MESH FIELD"),
        h("div", { className: "stat-grid" },
          ...[["MIN", meshStats?.min_k], ["MAX", meshStats?.max_k], ["MEAN", meshStats?.mean_k]].map(([label, value]) => h("div", { className: "stat-card", key: label }, h("span", null, label), h("strong", null, value == null ? "—" : value.toFixed(2)), h("small", null, "K")))),
        h("div", { className: "output-status" }, meshLoading ? "Mesh inference in progress" : meshError ? h("span", { className: "error-text" }, meshError) : meshStats ? "Live checkpoint output" : "Awaiting mesh inference"),
        h("div", { className: "probe-hint" }, h("span", { className: "probe-dot" }), "Click blade surface to probe a point")),

      h("section", { className: "panel analytics-panel" },
        h("div", { className: "panel-heading analytics-heading" }, h("div", null, h("span", { className: "eyebrow" }, "MESH ANALYTICS"), h("h2", null, "Temperature distribution")), h("span", { className: "muted small" }, "Current API response only")),
        h(Histogram, { values: meshTemperatures }))),
  );
}

createRoot(document.getElementById("root")).render(h(App));
