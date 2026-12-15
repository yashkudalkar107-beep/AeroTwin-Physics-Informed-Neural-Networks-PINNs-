
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

# Same neural network architecture used during training
class TemperatureMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)


BASE_DIR = Path(__file__).resolve().parent

# Load trained model
checkpoint = torch.load(
    BASE_DIR / "outputs" / "temperature_mlp.pth",
    map_location="cpu",
    weights_only=True
)

model = TemperatureMLP()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

target_mean = checkpoint["target_mean"]
target_std = checkpoint["target_std"]

# Load test dataset
with np.load(BASE_DIR / "data" / "heat_dataset.npz") as data:
    X = data["inputs"].astype(np.float32)
    y = data["targets"].astype(np.float32).reshape(-1, 1)

# Reproduce Day 3 test split
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))
test_idx = indices[int(0.8 * len(X)):]

X_test = torch.from_numpy(X[test_idx])
y_test = y[test_idx]

# Generate predictions
with torch.no_grad():
    predictions = model(X_test).numpy()

predictions = predictions * target_std + target_mean
predictions = predictions.flatten()
actual = y_test.flatten()

# Plot actual vs predicted temperatures
plt.figure(figsize=(8, 6))
plt.scatter(actual, predictions, alpha=0.4, s=12)

minimum = min(actual.min(), predictions.min())
maximum = max(actual.max(), predictions.max())
plt.plot([minimum, maximum], [minimum, maximum], "r--")

plt.xlabel("Actual Temperature (K)")
plt.ylabel("Predicted Temperature (K)")
plt.title("AeroTwin: Actual vs Predicted Temperature")
plt.grid(True)
plt.tight_layout()

output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)
plt.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
plt.show()

# Plot prediction errors
errors = predictions - actual

plt.figure(figsize=(8, 6))
plt.hist(errors, bins=40, edgecolor="black")
plt.xlabel("Prediction Error (K)")
plt.ylabel("Frequency")
plt.title("AeroTwin: Prediction Error Distribution")
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "prediction_errors.png", dpi=150)
plt.show()

print("Visualization completed successfully!")
