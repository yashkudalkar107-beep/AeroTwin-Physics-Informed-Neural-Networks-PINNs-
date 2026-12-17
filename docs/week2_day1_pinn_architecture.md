# AeroTwin Week 2 Day 1: PINN Architecture and Environment Plan

## Scope

Week 1 remains the supervised PyTorch MLP baseline. The Week 2 PINN will be added as an independent package under `scientific_ml/pinn/`; it will not replace or change the existing MLP. Day 1 defines this structure and the numerical approach. It does not implement or train a PINN.

## Planned package layout

```text
scientific_ml/
├── dataset.py                 # Existing Week 1 synthetic dataset
├── train_mlp.py               # Existing supervised MLP training
└── pinn/
    ├── __init__.py            # PINN package boundary
    ├── model.py               # Future network definition
    ├── physics.py             # Future PDE residual and physics loss
    ├── collocation.py         # Future interior point sampling
    ├── train.py               # Future DeepXDE training workflow
    └── requirements.txt       # PINN-only dependency declaration
```

This package boundary keeps PINN-specific dependencies and work separate from the Week 1 scripts.

## PINN architecture

The network takes four normalized inputs in the established order `(x, y, z, t)` and predicts one scalar temperature `T(x,y,z,t)`. Training will combine available labeled temperature data with a physics penalty evaluated at unlabeled interior collocation points. Initial and boundary condition terms can be added when their definitions are fixed. The Week 1 analytical benchmark uses the unit cube, normalized time interval `[0,1]`, and thermal diffusivity `alpha = 0.01`.

## DeepXDE's role

DeepXDE will provide the high-level scientific machine learning workflow: geometry and time-domain descriptions, point sampling, PDE data integration, loss aggregation, and training callbacks. The recommended backend is PyTorch, selected before importing DeepXDE with `DDE_BACKEND=pytorch`. DeepXDE will orchestrate the PINN workflow; the project can keep its own residual and sampling functions in `physics.py` and `collocation.py` for clarity and control.

## PyTorch autograd's role

The PyTorch backend provides automatic differentiation of the network output with respect to its coordinate inputs. The physics residual needs first derivatives `dT/dx`, `dT/dy`, `dT/dz`, and `dT/dt`, plus second spatial derivatives `d²T/dx²`, `d²T/dy²`, and `d²T/dz²`. The second derivatives are necessary because the heat equation contains a spatial Laplacian. The coordinate tensors must remain connected to the autograd graph, and derivative evaluation must retain the graph as needed to backpropagate the residual loss into model parameters.

## Governing residual

For constant diffusivity and no internal heat source, the Week 1 heat equation is:

```text
dT/dt = alpha * (d²T/dx² + d²T/dy² + d²T/dz²)
```

Define the residual:

```text
r(x,y,z,t) = dT/dt - alpha * (d²T/dx² + d²T/dy² + d²T/dz²)
```

The future physics loss is the mean squared residual over collocation points, `mean(r²)`. A combined objective can weight this term with supervised data error and initial/boundary condition penalties. Derivatives must be consistent with the coordinate and temperature scaling used by the network.

## Future collocation point generation

The planned sampler will produce thousands of reproducible points inside the normalized space-time domain `[0,1] x [0,1] x [0,1] x [0,1]`, in `(x,y,z,t)` column order. Uniform pseudorandom sampling with an explicit seed is a reasonable initial baseline; later experiments may compare low-discrepancy or adaptive sampling. Interior collocation points enforce the PDE. Boundary and initial points should be sampled and labeled separately when those constraints are introduced. Day 1 creates no points and runs no training.

## Environment findings and setup

Inspected environment: Python 3.13.12, PyTorch 2.15.0+cpu, CUDA unavailable, DeepXDE not installed. The current DeepXDE package metadata declares Python `>=3.9` and PyTorch `>=2.0`; the installed versions meet those declared minimums. The published Python classifiers currently list versions through 3.12, so Python 3.13 support is not explicitly represented by the classifiers. For the most conservative setup, use a separate Python 3.12 environment for PINN work and install the pinned dependency from `scientific_ml/pinn/requirements.txt`. Keep the current Week 1 environment intact.

PowerShell backend selection for a PINN session:

```powershell
$env:DDE_BACKEND = "pytorch"
python -m pip install -r scientific_ml\pinn\requirements.txt
```

Set the backend before importing `deepxde`. The setup command is documented for the next environment action; no dependency was installed during this planning step because the active interpreter is outside the current PyPI classifiers.
