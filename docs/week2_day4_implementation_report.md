# Week 2, Day 4: Physics Residual Validation

## Validation approach

The existing reference field was retained:

`T = 300 + 500 exp(-3 alpha pi^2 t) sin(pi x) sin(pi y) sin(pi z)`

For `S = sin(pi x) sin(pi y) sin(pi z)` and `E = exp(-3 alpha pi^2 t)`, the closed-form derivatives are:

- `dT/dt = -3 alpha pi^2 * 500 E S`
- `dT/dx = 500 E pi cos(pi x) sin(pi y) sin(pi z)`; the y and z forms permute the coordinates.
- `d2T/dx2 = -pi^2 * 500 E S`; the y and z second derivatives have the same form.

The tests compare PyTorch autograd against these formulas in float64 at multiple spatial points and at `t=0`, an intermediate time, and `t=1`. The derivative comparisons use `rtol=1e-12` and `atol=1e-12`; the float64 PDE residual is required to be below `1e-10`. The existing float32 PDE residual check, polynomial derivative check, and model-parameter gradient check remain in place.

## Results

Command:

```powershell
.\scientific_ml\.venv\Scripts\python.exe -m pytest scientific_ml/test_pinn_physics.py -q
```

Result: **5 passed in 4.69s**. The analytical residuals and all compared derivatives were finite and met their tolerances. The training-gradient test also continues to pass.

## Files changed

- Modified `scientific_ml/test_pinn_physics.py` with float64 derivative and residual validation.
- Created this report.

## Limitations

Validation uses the manufactured analytical field and a polynomial derivative fixture. It establishes correctness for the tested equation and coordinate convention, but does not establish accuracy for arbitrary material properties, geometries, or noisy measured data.
