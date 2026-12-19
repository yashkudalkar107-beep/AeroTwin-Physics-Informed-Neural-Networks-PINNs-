# Week 2, Day 3: Physics Loss and PINN Training Integration

## Existing functionality inspected

- `scientific_ml/pinn_physics.py` already implements the 3D transient heat residual using PyTorch autograd, the analytical temperature field, and `PhysicsInformedHeatLoss`. The loss returns weighted total loss and detached PDE, IC, and BC metrics.
- `scientific_ml/collocation.py` already provides seeded Latin hypercube, Sobol, and uniform samplers. Interior points span `(x, y, z, t)` in `[0, 1]^4`; initial points fix `t=0`; boundary points lie on one of the six cube faces.
- `scientific_ml/train_pinn.py` already constructs the physical-temperature `PINN`, builds one collocation batch, targets the analytical initial field and 300 K boundary, and passes these into the composite loss during both Adam and L-BFGS optimization.
- `scientific_ml/deepxde_pinn.py` independently sets up the DeepXDE PyTorch solver. No changes to that implementation or the Week 1 baseline were needed.
- Existing physics tests covered PDE derivatives, loss finiteness, gradient propagation, sampler domains, and a small DeepXDE step. They did not exercise the PyTorch training entry point.

## Integration gap found

The PyTorch training workflow was already integrated with all three physics loss terms. The gap was missing finite-value checks before optimizer steps and missing end-to-end tests proving that the training entry point routes collocation samples and targets correctly and changes model parameters.

## Changes made

- Added explicit non-finite loss and gradient checks in Adam and L-BFGS paths. Training now raises `FloatingPointError` instead of continuing with invalid values.
- Added an optional `output_dir` argument to `train_forward_pinn` so callers and tests can choose where training artifacts are written; the default output location remains the existing `scientific_ml/outputs` directory.
- Added `scientific_ml/test_train_pinn.py`, a one-step CPU training integration check. It records inputs to the existing loss class, verifies IC and BC targets and collocation roles, checks reported losses are finite, and confirms parameters update.
- The test avoids writing artifacts by mocking the save calls; it does not replace the actual optimizer or loss computation.

## Files created or modified

- Modified `scientific_ml/train_pinn.py`.
- Created `scientific_ml/test_train_pinn.py`.
- Created this report at `docs/week2_day3_implementation_report.md`.

## Tests executed and results

Command:

```powershell
.\scientific_ml\.venv\Scripts\python.exe -m pytest scientific_ml/test_pinn_physics.py scientific_ml/test_phase1.py scientific_ml/test_train_pinn.py -q
```

Result: **8 passed, 2 warnings in 9.92s**. Both warnings are the existing SciPy Sobol notice that the non-power-of-two sample sizes in sampler/audit tests do not retain Sobol balance properties. Those samples remain valid and within domain bounds.

The system Python and repository-root virtual environment did not contain the required testing dependencies; the `scientific_ml/.venv` environment was used for the passing run.

## Remaining limitations

- The training function uses one fixed collocation batch for each run rather than resampling every epoch.
- Default full training sizes and iteration counts remain intentionally expensive; this work verified the workflow with a small one-step run only.
- The analytical initial and zero-temperature-offset boundary targets match the current manufactured solution. A different physical setup will need corresponding target functions and boundary conditions.
- Sobol sampling with arbitrary non-power-of-two counts emits a SciPy balance warning; no sampler behavior was changed.
