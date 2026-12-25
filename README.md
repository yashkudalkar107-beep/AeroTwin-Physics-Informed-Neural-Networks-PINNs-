# AeroTwin

AeroTwin is a staged scientific machine learning project for exploring transient temperature prediction and an eventual interactive turbine digital twin. The current scientific workflow uses a manufactured analytical heat solution on a normalized unit cube. It has not been validated against real turbine CFD, sensor, or experimental data.

## Scientific ML implementation

### Week 1: supervised baseline

Week 1 generates synthetic samples from the analytical temperature field and trains a supervised PyTorch MLP mapping `(x, y, z, t)` to temperature. The baseline includes training, prediction, evaluation, and plots. It learns from synthetic target temperatures; it does not enforce the PDE as a training loss.

### Week 2: physics-informed models

Week 2 adds a custom PyTorch PINN workflow and a DeepXDE integration. The custom model combines PDE residual, initial-condition (IC), and boundary-condition (BC) losses. `scientific_ml/train_pinn.py` supports Adam warmup, optional periodic collocation resampling, and L-BFGS refinement. `scientific_ml/deepxde_pinn.py` constructs and trains a DeepXDE `TimePDE` using its PyTorch backend.

The governing equation is the 3D transient heat equation with constant diffusivity and no source:

`T_t = alpha (T_xx + T_yy + T_zz)`

The custom residual is `T_t - alpha (T_xx + T_yy + T_zz)`. PyTorch autograd computes the temporal derivative and spatial first and second derivatives. The current manufactured field is `T = 300 + 500 exp(-3 alpha pi^2 t) sin(pi x) sin(pi y) sin(pi z)`, with `alpha = 0.01`. The corresponding benchmark has 300 K on spatial faces and its analytical field at `t=0`.

`scientific_ml/collocation.py` supplies seeded uniform, Latin hypercube, and Sobol sampling for interior, initial, and boundary points. The training function accepts thousands of points by default and can refresh its full batch at a configured Adam epoch interval. L-BFGS uses the latest batch from Adam and does not resample during its refinement.

## Setup

Use Python 3.10 or newer. From the repository root in PowerShell:

```powershell
py -m venv scientific_ml\.venv
scientific_ml\.venv\Scripts\Activate.ps1
python -m pip install -r scientific_ml\requirements.txt
```

The requirements file includes PyTorch, NumPy, SciPy, pytest, and DeepXDE, along with the project's other scientific and service dependencies. `deepxde_pinn.py` selects the PyTorch backend before importing DeepXDE; if DeepXDE was already imported with another backend, use a fresh process.

Run the relevant scientific ML tests from the repository root:

```powershell
scientific_ml\.venv\Scripts\python.exe -m pytest -p no:cacheprovider scientific_ml\test_phase1.py scientific_ml\test_model.py scientific_ml\test_pinn_physics.py scientific_ml\test_train_pinn.py -q
```

## Repository map

```text
docs/                         Mathematical notes and Week 1/2 reports
frontend/                     Browser dashboard prototype
scientific_ml/dataset.py      Synthetic analytical dataset
scientific_ml/model.py        Shared MLP and checkpoint loader
scientific_ml/train_mlp.py    Week 1 supervised training
scientific_ml/pinn_physics.py Autograd PDE residual and composite PINN loss
scientific_ml/collocation.py  Interior, IC, and BC samplers
scientific_ml/train_pinn.py   Custom PyTorch PINN training
scientific_ml/deepxde_pinn.py DeepXDE PINN integration
scientific_ml/test_*.py       Scientific ML and PINN tests
```

The `scientific_ml/pinn/` package currently contains a package marker and its own DeepXDE requirement note; the active PINN modules remain directly under `scientific_ml/`.

## Known limitations

- The domain is the normalized unit cube with normalized time and fixed benchmark diffusivity.
- IC/BC targets correspond to the current manufactured analytical solution.
- Collocation refresh is periodic, not adaptive to residual hot spots. L-BFGS uses the final Adam batch.
- Short CPU tests verify integration and derivatives, not full convergence or production accuracy. GPU determinism has not been established.
- No real turbine CFD, experimental, or sensor validation has been performed; complex blade geometry, variable properties, heat sources, and measured boundary conditions are not represented.
- Frontend integration, inverse calibration, and deployment work remain future steps.

See [Week 2 Day 6 validation](docs/week2_day6_implementation_report.md) and [Week 2 Day 7 final report](docs/week2_day7_final_report.md) for implementation and test details.
