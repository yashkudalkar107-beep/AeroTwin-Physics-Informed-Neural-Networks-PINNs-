# Week 2, Day 5: Collocation Sampling Improvement

## Existing sampler review

`scientific_ml/collocation.py` already implements Latin hypercube, scrambled Sobol, and seeded uniform sampling. It returns tensors in `[N, 4]` coordinate order `(x, y, z, t)` over the unit space-time cube. Initial points hold `t=0`; boundary samples put at least one spatial coordinate on a cube face. The samplers were sufficient, so no duplicate or replacement sampler was added.

## Training integration change

`train_forward_pinn` now accepts `resample_interval`. When set to a positive integer, it generates a new full batch after each configured number of completed Adam epochs and recomputes IC targets for the new initial points. The BC target remains 300 K and is rebuilt for the refreshed boundary batch. Resampling uses the existing sampler and a deterministic seed derived from the run seed and epoch. `None` (the default) preserves the previous fixed-batch behavior. L-BFGS uses the latest batch generated during Adam.

## Tests and results

The existing sampler coverage checks domain bounds, coordinate dimensions, initial time, and boundary faces for all three methods. It also draws 4096 uniform points, checks exact reproducibility for equal seeds, and verifies different seeds produce different samples. Training integration runs five small CPU Adam epochs with an interval of two. It checks that batches are reused for two epochs and refreshed at the configured interval, and that correct IC/BC targets are passed into the existing physics loss. It confirms finite losses and an optimizer parameter update.

Command:

```powershell
.\scientific_ml\.venv\Scripts\python.exe -m pytest scientific_ml/test_phase1.py scientific_ml/test_train_pinn.py -q
```

Result: **5 passed, 2 warnings in 6.77s**. The warnings are SciPy's expected Sobol balance warnings for non-power-of-two sample counts in the existing sampler and audit tests.

## Files changed

- Modified `scientific_ml/train_pinn.py` to add optional periodic resampling.
- Modified `scientific_ml/test_phase1.py` to check distinct seeds.
- Modified `scientific_ml/test_train_pinn.py` to verify resampling through the training loss.
- Created this report.

## Limitations

- The supported domain and time interval remain fixed at `[0, 1]`; general configurable domains are not part of the current sampler API.
- Resampling is periodic rather than adaptive. It does not target regions with higher residuals.
- L-BFGS uses the final Adam collocation batch without further resampling.
- Non-power-of-two Sobol samples remain valid but may not retain Sobol balance properties, as SciPy reports.
