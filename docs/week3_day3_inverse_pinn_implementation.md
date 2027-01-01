# Week 3 — Day 3: Inverse PINN Implementation and Training Experiments

**Date:** 29 December 2026  
**Project:** AeroTwin — Physics-Informed Neural Network Digital Twin

## 1. Objective

The objective was to implement the inverse Physics-Informed Neural Network (PINN) for estimating unknown thermal diffusivity from synthetic temperature sensor observations.

Unlike the forward PINN, which predicts temperature using a known thermal diffusivity, the inverse PINN learns both the temperature field and the unknown thermal diffusivity parameter, alpha.

## 2. Sensor Dataset Preparation

The synthetic sensor dataset generated earlier was used for inverse-model training.

- Parameter - Configuration 
- Number of sensors - 50 
- Time steps per sensor - 10 
- Total observations - 500 
- Noise standard deviation - 2 K 
- Random seed - 42 
- Reference thermal diffusivity - 0.01 

The dataset was stored at:

`scientific_ml/data/sensor_observations.csv`

The CSV contains sensor ID, spatial coordinates, time and observed temperature.

## 3. Physics Module Implementation

Created:

`scientific_ml/pinn_physics.py`

The module contains:

- Default thermal diffusivity.
- Base temperature and temperature amplitude constants.
- Analytical temperature calculation.
- Heat-equation PDE residual calculation.

The governing equation used was:

\[
\frac{\partial T}{\partial t}
=
\alpha\left(
\frac{\partial^2 T}{\partial x^2}
+
\frac{\partial^2 T}{\partial y^2}
+
\frac{\partial^2 T}{\partial z^2}
\right)
\]

The PDE residual was calculated using PyTorch automatic differentiation.

\[
R=T_t-\alpha(T_{xx}+T_{yy}+T_{zz})
\]

## 4. Collocation Point Generation

Created:

`scientific_ml/collocation.py`

Implemented sampling functions for:

- Interior points used for PDE enforcement.
- Initial-condition points at time zero.
- Boundary points on the six faces of the normalized spatial domain.

The training configuration used:

- Point type -  Number 
- Interior - 512 
- Initial - 256 
- Boundary - 256
- Total - 1,024 

Reproducible random seeds were used for sampling.

## 5. Inverse PINN Architecture

Created:

`scientific_ml/inverse_pinn.py`

The implementation includes:

- Existing TemperaturePINN backbone.
- Trainable thermal diffusivity parameter.
- Softplus transformation to ensure positive diffusivity.
- Sensor observation loading and validation.
- Initial-temperature calculation.
- Combined inverse-PINN loss calculation.

The total loss was defined as:

\[
L =
L_{\text{sensor}}+
L_{\text{PDE}}+
L_{\text{initial}}+
L_{\text{boundary}}
\]

Each component serves a different purpose:

- Loss - Purpose 
- Sensor loss - Matches predictions with measured sensor temperatures. 
- PDE loss - Enforces the heat-conduction equation. 
- Initial loss - Enforces the initial temperature distribution. 
- Boundary loss - Enforces the boundary temperature conditions. 

## 6. Training Pipeline

Created:

`scientific_ml/train_inverse_pinn.py`

The training pipeline included:

- Loading sensor observations.
- Splitting sensors into training and validation groups.
- Keeping observations from the same physical sensor in the same partition.
- Generating collocation points.
- Initializing the inverse PINN.
- Optimizing the backbone and thermal diffusivity using Adam.
- Recording training losses, validation MSE and estimated alpha.
- Saving model checkpoints and training history.

### Initial training configuration

- Parameter - Value 
- Initial alpha - 0.005 
- Epochs - 2,000
- Backbone learning rate - 0.001 
- Alpha learning rate - 0.01 
- Physics loss weight - 10 
- Training sensors - 40 
- Validation sensors - 10 

## 7. Training Results and Experiments

The first 500-epoch experiment produced an estimated alpha of approximately 0.006859.

A subsequent 2,000-epoch experiment produced:

- Metric - Result -
- Best validation epoch - 1,979
- Best validation MSE - 81.7172 K² 
- Best estimated alpha - 0.005699 
- Reference alpha - 0.010000 
- Approximate relative error - 43.01% 

The training experiment therefore did not reliably recover the reference thermal diffusivity.

## 8. Analytical Benchmark

To investigate whether the synthetic dataset itself was suitable for estimating alpha, an independent analytical parameter-estimation benchmark was performed.

The benchmark produced:

- Metric - Result 
- Reference alpha - 0.010000 
- Analytical estimated alpha - 0.01000645 
- Temperature MSE - 4.0928 K² 

This result indicated that the synthetic observations contained sufficient information for accurate parameter estimation.

The difference between the analytical benchmark and the neural inverse-PINN result suggested that the optimization strategy and parameter identifiability required further investigation.

## 9. Testing and Verification

The implementation was checked through:

- Python compilation.
- Positive-alpha parameter verification.
- Gradient-flow checks for the trainable alpha parameter.
- Physics-residual gradient checks.
- Collocation point shape and domain checks.
- Sensor dataset validation.
- Automated unit tests.

The complete test suite reached **30 passing tests** after the sensor-generation, physics and collocation tests were added.

## 10. Issues Identified

The main technical issue was inaccurate thermal diffusivity recovery despite the model having a valid gradient path.

Possible contributing factors included:

- Simultaneous optimization of the neural-network weights and physical parameter.
- Difficulty identifying alpha while the network independently adjusts its temperature predictions.
- Optimization instability and sensitivity to loss weighting.
- Validation temperature error not necessarily corresponding to accurate physical-parameter recovery.

Increasing epochs alone did not resolve the problem.

## 11. Conclusion

The inverse-PINN implementation was developed with a trainable positive thermal diffusivity, automatic-differentiation-based PDE residual, sensor-data loss, initial and boundary constraints, collocation sampling and a complete training pipeline.

Although the initial training experiments did not recover the reference alpha accurately, the analytical benchmark demonstrated that the synthetic dataset was suitable for parameter estimation.

Further work was required to improve inverse optimization and parameter recovery.

**Next step:** Investigate a more effective optimization strategy, improve thermal diffusivity recovery, and independently validate the resulting checkpoint.