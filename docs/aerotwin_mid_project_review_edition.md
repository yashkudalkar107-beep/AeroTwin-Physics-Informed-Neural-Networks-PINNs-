# AeroTwin Mid-Project Review Dashboard

## Dashboard features

The frontend now has a responsive dark aerospace-style review layout with a top status bar, normalized model inputs, 3D thermal visualization, prediction outputs, and a compact mesh-temperature distribution. The left panel provides numeric entry and a slider for normalized x, y, z, and time, plus Run Prediction and Reset Inputs. Values outside `[0,1]`, empty values, and nonfinite values are rejected in the UI before a request.

The center retains the procedural turbine blade, camera, lighting, heatmap, and wireframe. The time slider requests actual temperatures for all 864 mesh vertices at the selected normalized time. Clicking the rendered blade adds a probe marker, converts the hit point to normalized model coordinates, and requests a one-point prediction. Point requests are sequenced so a slower earlier request cannot replace a newer selection. Mesh and point requests maintain independent outputs.

The right panel displays the selected-point prediction and normalized coordinates/time, plus current mesh min/max/mean. The bottom histogram is computed only from the current mesh prediction array; it does not show fabricated or historical values. The heatmap keeps its fixed 300–800 K scale. Heatmap and wireframe controls remain independent. Loading, API status, validation, and error messages are visible; there is no analytical fallback.

## Input and output workflow

1. Enter normalized x/y/z/t values or adjust their sliders.
2. Select **Run Prediction** to call the existing `POST /predict` contract with a one-row `vertices_xyz` array and normalized `time`.
3. The backend returns the hard-condition seed 73 model prediction in Kelvin; the UI displays it only after success.
4. The mesh workflow independently requests the same hard model for every mesh vertex at its current time and updates vertex colors, statistics, and histogram from that response.
5. Clicking the blade fills x/y/z from the hit location and runs a point prediction at the current normalized time.

## Checkpoint and API

The API defaults to `scientific_ml/outputs/hard_condition_experiment/hard_seed_73_bundle.pt`; it loads the explicit `model_type=hard_condition` metadata. The health endpoint reports loaded model type and checkpoint path. The prediction request/response contract is unchanged; only health metadata was extended. The checkpoint was not modified. Coordinates and time are normalized model inputs, not physical dimensions or turbine operating settings.

Start the backend from the repository root:

```powershell
scientific_ml\.venv\Scripts\python.exe -m uvicorn scientific_ml.inference_api:app --host 127.0.0.1 --port 8001
```

Serve the static frontend from `frontend/` (for example, using the project Python `http.server` on port 8000). CORS allows `localhost:8000` and `127.0.0.1:8000`.

## Validation results

- Full scientific ML test suite: **19 passed, 2 existing Sobol warnings**.
- `node --check frontend/js/app.js`: passed.
- `node --check frontend/js/blade3d.js`: passed.
- Live API health reported ready with the hard-condition seed 73 checkpoint.
- The previous live integration smoke test sent 864 mesh vertices and received 864 predictions; t=0 and t=1 changed mesh mean temperature by 69.90 K; invalid coordinates returned 422. The dashboard retains this request path and response mapping.
- Responsive desktop/tablet/mobile CSS was reviewed and includes single-column stacking at smaller widths.
- Browser automation/executable was not available. No browser-console interaction test or screenshot is claimed.

## Limitations and postponed work

The blade remains procedural demonstration geometry and is not calibrated turbine CAD. Its mapped coordinates are normalized model coordinates. The UI does not display physical distance, RPM, pressure, cooling flow, material properties, CFD comparisons, or experimental sensor data. The histogram summarizes the current mesh only. No user accounts, data persistence, historical run comparison, advanced charting, deployment packaging, or final-stage CFD/sensor calibration was added; these remain out of mid-project scope.
