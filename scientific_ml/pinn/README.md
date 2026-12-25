# PINN package note

The active Week 2 PINN implementation is currently organized in the parent `scientific_ml/` package rather than inside this subpackage:

- `pinn_physics.py`: PyTorch autograd derivatives, heat-equation residual, and composite PDE/IC/BC loss.
- `collocation.py`: seeded uniform, Latin hypercube, and Sobol sampling.
- `train_pinn.py`: custom PyTorch PINN with Adam, optional periodic resampling, and L-BFGS.
- `deepxde_pinn.py`: DeepXDE `TimePDE` implementation configured for its PyTorch backend.

This directory is a package marker and dependency note, not a separate implementation. Its `requirements.txt` pins DeepXDE 1.15.1 and documents the PyTorch backend. The project-wide dependency set is in `../requirements.txt`; install from the repository root with `python -m pip install -r scientific_ml/requirements.txt`.

See the [root README](../../README.md) for setup and test commands, and the [Week 2 Day 7 report](../../docs/week2_day7_final_report.md) for architecture, validation, and limitations.
