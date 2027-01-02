# Week 3 Day 4: Inverse PINN Training and Validation

## Objective
Validate the team's inverse Physics-Informed Neural Network (PINN)
using synthetic sensor observations and estimate thermal diffusivity.

## Training Configuration
- Sensors: 50
- Training observations: 400
- Validation observations: 100
- Optimizer: Adam followed by L-BFGS
- Adam epochs: 1,200
- L-BFGS outer steps: 15
- Initial thermal diffusivity: 0.005
- Reference thermal diffusivity: 0.01

## Training Results

| Metric | Result |
|---|---:|
| Estimated alpha | 0.009824 |
| Reference alpha | 0.010000 |
| Relative error | 1.76% |
| Validation MAE | 2.1887 K |
| Validation RMSE | 2.7807 K |
| Training duration | 35.75 seconds |

## Independent Evaluation
The saved checkpoint was evaluated using the held-out sensor locations.

- Total sensors: 50
- Held-out sensors: 10
- Held-out observations: 100
- Estimated alpha: 0.009824
- Alpha relative error: 1.756%
- Temperature MSE: 7.7324 K²
- Temperature MAE: 2.1887 K
- Temperature RMSE: 2.7807 K

## Validation Checks
- Python compilation completed successfully.
- Automated test suite: 16 passed.
- Three warnings were reported.
- Adam and L-BFGS training completed successfully.
- Independent checkpoint evaluation completed successfully.

## Limitations
The results are based on synthetic observations and a normalized
benchmark domain. They do not establish accuracy on real turbine
measurements or validate physical material conductivity.

## Conclusion
The inverse PINN recovered the reference thermal diffusivity with
approximately 1.76% relative error on the synthetic benchmark.