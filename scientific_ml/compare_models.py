
from pathlib import Path

import torch
import torch.nn as nn

from train_pinn import PINN, analytical_temperature

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

torch.manual_seed(123)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def main():
    # Load supervised MLP
    mlp_checkpoint = torch.load(
        OUTPUT_DIR / "temperature_mlp.pth",
        map_location=device,
        weights_only=True,
    )

    mlp = TemperatureMLP().to(device)
    mlp.load_state_dict(mlp_checkpoint["model_state_dict"])
    mlp.eval()

    target_mean = mlp_checkpoint["target_mean"]
    target_std = mlp_checkpoint["target_std"]

    # Load PINN
    pinn = PINN().to(device)
    pinn.load_state_dict(
        torch.load(
            OUTPUT_DIR / "temperature_pinn.pt",
            map_location=device,
            weights_only=True,
        )
    )
    pinn.eval()

    # Identical test points for both models
    test_points = torch.rand(1000, 4, device=device)

    with torch.no_grad():
        actual = analytical_temperature(test_points)

        mlp_scaled = mlp(test_points)
        mlp_predictions = mlp_scaled * target_std + target_mean

        pinn_predictions = pinn(test_points)

        mlp_mae, mlp_rmse = calculate_metrics(
            mlp_predictions, actual
        )
        pinn_mae, pinn_rmse = calculate_metrics(
            pinn_predictions, actual
        )

    print("\nAeroTwin: MLP vs PINN Comparison")
    print("-" * 45)
    print(f"{'Model':<12} {'MAE (K)':>12} {'RMSE (K)':>12}")
    print("-" * 45)
    print(f"{'MLP':<12} {mlp_mae:>12.4f} {mlp_rmse:>12.4f}")
    print(f"{'PINN':<12} {pinn_mae:>12.4f} {pinn_rmse:>12.4f}")

    if mlp_mae < pinn_mae:
        print("\nMLP has lower MAE on this test set.")
    elif pinn_mae < mlp_mae:
        print("\nPINN has lower MAE on this test set.")
    else:
        print("\nBoth models have the same MAE.")


if __name__ == "__main__":
    main()
