
from pathlib import Path

import torch

from train_pinn import (
    PINN,
    analytical_temperature,
    physics_residual,
    sample_initial_points,
    sample_boundary_points,
    BASE_TEMPERATURE,
    TEMPERATURE_AMPLITUDE,
)

# Day 7 optimization settings
EPOCHS = 3000
LEARNING_RATE = 0.0005

PHYSICS_WEIGHT = 1.0
INITIAL_WEIGHT = 5.0
BOUNDARY_WEIGHT = 5.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)


def main():
    model = PINN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print(f"Training optimized PINN on: {DEVICE}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        # Physics loss
        interior = torch.rand(256, 4, device=DEVICE)
        residual = physics_residual(model, interior)

        physics_loss = torch.mean(
            (residual / TEMPERATURE_AMPLITUDE) ** 2
        )

        # Initial condition loss
        initial = sample_initial_points(128)
        initial_target = analytical_temperature(initial)

        initial_loss = torch.mean(
            (
                (model(initial) - initial_target)
                / TEMPERATURE_AMPLITUDE
            ) ** 2
        )

        # Boundary condition loss
        boundary = sample_boundary_points(128)

        boundary_loss = torch.mean(
            (
                (model(boundary) - BASE_TEMPERATURE)
                / TEMPERATURE_AMPLITUDE
            ) ** 2
        )

        # Weighted total loss
        total_loss = (
            PHYSICS_WEIGHT * physics_loss
            + INITIAL_WEIGHT * initial_loss
            + BOUNDARY_WEIGHT * boundary_loss
        )

        total_loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 300 == 0:
            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Total: {total_loss.item():.6f} | "
                f"Physics: {physics_loss.item():.6f} | "
                f"Initial: {initial_loss.item():.6f} | "
                f"Boundary: {boundary_loss.item():.6f}"
            )

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "temperature_pinn_optimized.pt"
    torch.save(model.state_dict(), checkpoint_path)

    # Evaluate against analytical temperature
    model.eval()
    torch.manual_seed(123)
    test_points = torch.rand(1000, 4, device=DEVICE)

    with torch.no_grad():
        predictions = model(test_points)
        actual = analytical_temperature(test_points)

        mae = torch.mean(
            torch.abs(predictions - actual)
        ).item()

        rmse = torch.sqrt(
            torch.mean((predictions - actual) ** 2)
        ).item()

    print("\nOptimized PINN training completed!")
    print(f"Test MAE: {mae:.4f} K")
    print(f"Test RMSE: {rmse:.4f} K")
    print(f"Model saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
