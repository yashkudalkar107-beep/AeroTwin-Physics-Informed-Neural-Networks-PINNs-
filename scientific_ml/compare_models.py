
from pathlib import Path

import torch
import torch.nn as nn

from train_pinn import PINN, analytical_temperature

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Original supervised MLP architecture
class TemperatureMLP(nn.Module):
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
        return self.network(x)


def calculate_metrics(predictions, actual):
    mae = torch.mean(torch.abs(predictions - actual))
    rmse = torch.sqrt(torch.mean((predictions - actual) ** 2))
    return mae.item(), rmse.item()


def load_pinn(filename):
    model = PINN().to(DEVICE)
    checkpoint = torch.load(
        OUTPUT_DIR / filename,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint)
    model.eval()
    return model


def main():
    # Load supervised MLP
    mlp_checkpoint = torch.load(
        OUTPUT_DIR / "temperature_mlp.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    mlp = TemperatureMLP().to(DEVICE)
    mlp.load_state_dict(mlp_checkpoint["model_state_dict"])
    mlp.eval()

    target_mean = mlp_checkpoint["target_mean"]
    target_std = mlp_checkpoint["target_std"]

    # Load both PINNs
    original_pinn = load_pinn("temperature_pinn.pt")
    optimized_pinn = load_pinn("temperature_pinn_optimized.pt")

    # Same test points for all three models
    torch.manual_seed(123)
    test_points = torch.rand(1000, 4, device=DEVICE)

    with torch.no_grad():
        actual = analytical_temperature(test_points)

        mlp_predictions = (
            mlp(test_points) * target_std + target_mean
        )
        original_predictions = original_pinn(test_points)
        optimized_predictions = optimized_pinn(test_points)

        results = {
            "MLP": calculate_metrics(mlp_predictions, actual),
            "Original PINN": calculate_metrics(
                original_predictions, actual
            ),
            "Optimized PINN": calculate_metrics(
                optimized_predictions, actual
            ),
        }

    print("\nAeroTwin: Three-Model Comparison")
    print("-" * 48)
    print(f"{'Model':<20} {'MAE (K)':>12} {'RMSE (K)':>12}")
    print("-" * 48)

    for name, (mae, rmse) in results.items():
        print(f"{name:<20} {mae:>12.4f} {rmse:>12.4f}")

    best_model = min(results, key=lambda name: results[name][0])
    print(f"\nLowest MAE: {best_model}")


if __name__ == "__main__":
    main()
