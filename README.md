# AeroTwin — Industrial Digital Twin

## Project Overview

AeroTwin is a staged scientific machine learning project for exploring transient temperature fields in turbine blade systems.

The project aims to combine governing heat-transfer equations, machine learning, and interactive 3D visualization to develop an industrial thermal digital twin prototype.

## Problem and Objectives

Industrial thermal systems are complex and expensive to model. AeroTwin aims to explore scientific machine learning approaches for thermal prediction and visualization.

The main objectives are:

- Study transient heat conduction in three-dimensional systems.
- Establish a mathematical foundation for temperature prediction.
- Generate synthetic analytical temperature datasets.
- Develop a supervised neural network baseline.
- Introduce Physics-Informed Neural Networks (PINNs).
- Develop an interactive 3D digital twin dashboard.

## Planned Architecture

- `scientific_ml/` — Analytical data generation, neural network development, training, prediction, and evaluation.
- `docs/` — Mathematical derivation, assumptions, and technical documentation.
- `frontend/` — Planned interactive React and Three.js dashboard.

## Mathematical Foundation

The general transient heat conduction equation is:

$$
\rho c_p \frac{\partial T}{\partial t}
= k\nabla^2 T + Q
$$

Assuming constant homogeneous isotropic material properties and no internal heat source, the equation reduces to:

$$
\frac{\partial T}{\partial t}
= \alpha \nabla^2 T
$$

Where:

- T = Temperature
- t = Time
- k = Thermal conductivity
- ρ = Material density
- cp = Specific heat capacity
- Q = Internal heat source
- α = Thermal diffusivity

Thermal diffusivity is defined as:

$$
\alpha = \frac{k}{\rho c_p}
$$

The planned analytical benchmark uses α = 0.01 on normalized space and time.

The closed-form temperature field is:

$$
T = 300 + 500e^{-3\alpha\pi^2t}
\sin(\pi x)\sin(\pi y)\sin(\pi z)
$$

Detailed assumptions, derivation, and limitations are documented in the [mathematical model note](docs/week1_mathematical_model.md).

## Technology Stack

### Scientific Machine Learning

- Python
- NumPy
- PyTorch
- Matplotlib
- Scikit-learn

### Planned Frontend

- React
- Vite
- Three.js
- React Three Fiber
- Drei
- Lucide Icons

### Development Tools

- Visual Studio Code
- Git
- GitHub

## Environment Setup

Use Python 3.10 or newer.

Create a virtual environment:

```powershell
py -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r scientific_ml\requirements.txt
```

## Current Project Structure

```text
AeroTwin/
├── docs/
│   └── week1_mathematical_model.md
├── scientific_ml/
│   └── requirements.txt
├── .gitignore
└── README.md
```

## Development Progress

### Week 1 — Day 1

- [x] Project initialization
- [x] Problem statement and objectives
- [x] Technology stack selection
- [x] Mathematical foundation documentation
- [x] Python dependency configuration
- [x] Synthetic dataset generation
- [x] Neural network implementation
- [x] Model training
- [x] Prediction and evaluation
- [ ] Frontend development
- [ ] 3D turbine blade visualization

### Day 3 – Neural Network Training

- Implemented a PyTorch MLP neural network.
- Trained the model using synthetic temperature data.
- Evaluated predictions on unseen test data.
- Test MAE: 7.4425
- Test RMSE: 9.8128
- Saved the trained model locally.

### Day 4 - Model Prediction and Evaluation

- Implemented `predict.py` for temperature prediction.
- Implemented `evaluate.py` for model evaluation.
- Evaluated the model on 2,400 test samples.
- Test MAE: 7.4425 K
- Test RMSE: 9.8128 K
- Successfully tested temperature prediction.

### Day 5 - Model Visualization

- Created `plot.py` using Matplotlib.
- Generated an actual vs predicted temperature scatter plot.
- Generated a prediction error distribution histogram.
- Saved both visualizations as PNG files.
- Added the visualizations to `scientific_ml/figures/` for project documentation.

![Actual vs Predicted Temperature](scientific_ml/figures/actual_vs_predicted.png)

![Prediction Error Distribution](scientific_ml/figures/prediction_errors.png)

### Day 6 - Physics-Informed Neural Network (PINN)

- Implemented a Physics-Informed Neural Network using PyTorch.
- Added a physics loss based on the 3D heat equation.
- Enforced initial and boundary conditions during training.
- Trained the PINN for 1,000 epochs.
- Created `train_pinn.py` and `compare_models.py`.
- Evaluated the supervised MLP and PINN on the same 1,000 randomly generated test points.

#### Model Comparison

| Model | MAE (K) | RMSE (K) |
|---|---:|---:|
| Supervised MLP | 7.3596 | 9.5670 |
| PINN | 21.6350 | 29.2654 |

**Observation:** The supervised MLP achieved lower prediction errors on this test set. Further PINN optimization and loss-weight tuning may improve its performance.

**Note:** Trained model checkpoints are stored locally in `scientific_ml/outputs/` and are not committed to GitHub.

### Day 7 - PINN Optimization and Model Comparison

- Created `scientific_ml/optimize_pinn.py` to improve PINN training.
- Increased training epochs from 1,000 to 3,000.
- Reduced the learning rate from 0.001 to 0.0005.
- Increased initial-condition and boundary-condition loss weights from 1 to 5.
- Saved the optimized model locally as `temperature_pinn_optimized.pt`.
- Updated `compare_models.py` to evaluate all three models on the same 1,000 test points.

#### Day 7 Model Comparison

| Model | MAE (K) | RMSE (K) |
|---|---:|---:|
| Supervised MLP | 7.3579 | 9.6585 |
| Original PINN | 20.3259 | 27.2020 |
| Optimized PINN | 11.8264 | 14.8997 |

**Results:** The optimized PINN reduced MAE by approximately 41.8% and RMSE by approximately 45.2% compared with the original PINN on the shared test set.

**Observation:** The supervised MLP still achieved the lowest prediction errors. Further PINN training and optimization may improve accuracy.

**Note:** Model checkpoints are stored locally in `scientific_ml/outputs/` and are not committed to GitHub.

## Current Limitations

The proposed analytical temperature field is a synthetic benchmark, not turbine sensor data or CFD simulation data.

The mathematical domain is a normalized unit cube with normalized time. The supervised PyTorch neural network baseline has been trained and evaluated on synthetic temperature data. Physics-informed loss and frontend integration remain planned development stages.

## Roadmap

- **Week 1:** Mathematical foundation, synthetic dataset, supervised neural network baseline, and dashboard prototype.
- **Week 2:** Physics-informed residual and initial/boundary constraints.
- **Week 3:** Inverse parameter estimation and sensor-informed calibration.
- **Week 4:** Model integration with the 3D digital twin and deployment optimization.

## Project Status

Under active development.
