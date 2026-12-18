# AeroTwin — Week 1 Implementation Report

## 1. Project Overview

AeroTwin is an industrial digital twin project designed to study and predict temperature distribution inside a turbine blade using Scientific Machine Learning.

Week 1 focuses on establishing a supervised neural network baseline using synthetic temperature data. This baseline will serve as a reference for future Physics-Informed Neural Network (PINN) development.

## 2. Mathematical Foundation

The project is based on the transient heat conduction equation:

\[
\rho c_p \frac{\partial T}{\partial t}
=
k \nabla^2 T + Q
\]

For a simplified case with constant material properties and no internal heat generation, the equation becomes:

\[
\frac{\partial T}{\partial t}
=
\alpha \nabla^2 T
\]

where:
- \(T\) represents temperature.
- \(t\) represents time.
- \(\alpha\) represents thermal diffusivity.
- \(\nabla^2\) represents the spatial Laplacian.

## 3. Synthetic Dataset Generation

A synthetic dataset is generated using an analytical temperature function:

\[
T = 300 + 500e^{-3\alpha\pi^2t}
\sin(\pi x)\sin(\pi y)\sin(\pi z)
\]

The model uses four input features:
- X-coordinate
- Y-coordinate
- Z-coordinate
- Time

The target variable is temperature.

The dataset contains 12,000 samples and is divided into training and testing subsets.

## 4. Neural Network Architecture

The Week 1 baseline uses a Multilayer Perceptron (MLP) implemented using PyTorch.

Architecture:
- Input layer: 4 neurons
- Hidden layers: 4 layers with 64 neurons each
- Activation function: Tanh
- Output layer: 1 neuron
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam

## 5. Model Evaluation

The model is evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R²)

Evaluation is performed on synthetic test data. These results represent baseline performance and are not validation against real turbine measurements.

## 6. Current Limitations

The current implementation is a supervised MLP baseline, not yet a complete Physics-Informed Neural Network.

The dataset is synthetic and based on a simplified analytical heat equation. Real turbine geometry, experimental measurements, material variations and complex boundary conditions are not yet incorporated.

## 7. Future Development

The next development phase will focus on:

1. Introducing physics-based loss using the heat equation.
2. Calculating PDE residuals using automatic differentiation.
3. Generating collocation points within the computational domain.
4. Combining data loss with physics-informed PDE residual, initial condition, and boundary condition losses.
