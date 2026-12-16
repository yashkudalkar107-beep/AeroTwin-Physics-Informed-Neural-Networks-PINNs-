import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { TurbineBladeScene } from "./blade3d.js";

const h = React.createElement;

function App() {
  const [timeSec, setTimeSec] = useState(0.0);
  const [wireframe, setWireframe] = useState(false);
  const mountRef = useRef(null);
  const sceneRef = useRef(null);

  useEffect(() => {
    if (mountRef.current && !sceneRef.current) {
      sceneRef.current = new TurbineBladeScene(mountRef.current);
      sceneRef.current.updateThermalField(0.0);
    }
    return () => {
      sceneRef.current?.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    sceneRef.current?.updateThermalField(timeSec);
  }, [timeSec]);

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.material.wireframe = wireframe;
    }
  }, [wireframe]);

  return h(
    "div",
    { className: "shell" },
    h(
      "header",
      { className: "header" },
      h("h1", null, "AeroTwin — 3D Turbine Blade Digital Twin"),
      h("span", { className: "badge" }, "React + Three.js")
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
          { className: "card" },
          h("label", null, `Time t = ${timeSec.toFixed(2)} s`),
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
          h("label", { style: { display: "flex", gap: "8px", marginTop: "8px", cursor: "pointer" } },
            h("input", { type: "checkbox", checked: wireframe, onChange: (e) => setWireframe(e.target.checked) }),
            "Wireframe Mesh"
          )
        )
      )
    )
  );
}

createRoot(document.getElementById("root")).render(h(App));
