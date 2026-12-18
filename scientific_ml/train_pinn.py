
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Project configuration
ALPHA = 0.01
BASE_TEMPERATURE = 300.0
TEMPERATURE_AMPLITUDE = 500.0
EPOCHS = 1000

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Neural network
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # Normalize temperature for more stable training
        return BASE_TEMPERATURE + TEMPERATURE_AMPLITUDE * self.network(x)


# Analytical solution for initial/boundary conditions
def analytical_temperature(points):
    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]
    t = points[:, 3:4]

    return BASE_TEMPERATURE + TEMPERATURE_AMPLITUDE * (
        torch.exp(-3 * ALPHA * torch.pi**2 * t)
        * torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )


# Heat equation residual: T_t - alpha * Laplacian(T)
def physics_residual(model, points):
    points = points.detach().clone().requires_grad_(True)
    temperature = model(points)

    first_derivatives = torch.autograd.grad(
        temperature,
        points,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]

    temperature_t = first_derivatives[:, 3:4]

    laplacian = 0.0

    for axis in range(3):
        second_derivatives = torch.autograd.grad(
            first_derivatives[:, axis:axis + 1],
            points,
            grad_outputs=torch.ones_like(
                first_derivatives[:, axis:axis + 1]
            ),
            create_graph=True,
        )[0]

        laplacian = laplacian + second_derivatives[:, axis:axis + 1]

    return temperature_t - ALPHA * laplacian


def sample_initial_points(count):
    xyz = torch.rand(count, 3, device=DEVICE)
    t = torch.zeros(count, 1, device=DEVICE)
    return torch.cat([xyz, t], dim=1)


def sample_boundary_points(count):
    points = torch.rand(count, 4, device=DEVICE)
    axis = torch.randint(0, 3, (count,), device=DEVICE)
    side = torch.randint(0, 2, (count,), device=DEVICE).float()
    points[torch.arange(count, device=DEVICE), axis] = side
    return points


def main():
    model = PINN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"Training PINN on: {DEVICE}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        # Interior points for enforcing the heat equation
        interior = torch.rand(256, 4, device=DEVICE)
        residual = physics_residual(model, interior)
        physics_loss = torch.mean((residual / TEMPERATURE_AMPLITUDE) ** 2)

        # Initial condition at t = 0
        initial = sample_initial_points(128)
        initial_target = analytical_temperature(initial)
        initial_loss = torch.mean(
            ((model(initial) - initial_target) / TEMPERATURE_AMPLITUDE) ** 2
        )

        # Boundary condition: temperature = 300 K
        boundary = sample_boundary_points(128)
        boundary_loss = torch.mean(
            ((model(boundary) - BASE_TEMPERATURE) / TEMPERATURE_AMPLITUDE) ** 2
        )

        total_loss = physics_loss + initial_loss + boundary_loss
        total_loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 100 == 0:
            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Total: {total_loss.item():.6f} | "
                f"Physics: {physics_loss.item():.6f} | "
                f"Initial: {initial_loss.item():.6f} | "
                f"Boundary: {boundary_loss.item():.6f}"
            )

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "temperature_pinn.pt"
    torch.save(model.state_dict(), checkpoint_path)

    # Test on independently sampled points
    model.eval()
    test_points = torch.rand(1000, 4, device=DEVICE)

    with torch.no_grad():
        predictions = model(test_points)
        actual = analytical_temperature(test_points)

        mae = torch.mean(torch.abs(predictions - actual)).item()
        rmse = torch.sqrt(torch.mean((predictions - actual) ** 2)).item()

    print("\nPINN training completed!")
    print(f"Test MAE: {mae:.4f} K")
    print(f"Test RMSE: {rmse:.4f} K")
    print(f"Model saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
