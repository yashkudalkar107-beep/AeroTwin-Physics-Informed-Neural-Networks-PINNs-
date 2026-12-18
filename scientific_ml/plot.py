"""Generate parity and error-distribution plots into scientific_ml/figures/."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from scientific_ml.model import load_temperature_checkpoint
except ImportError:  # Support running directly as `python scientific_ml/plot.py`
    from model import load_temperature_checkpoint

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Load trained model
model, target_mean, target_std = load_temperature_checkpoint(
    BASE_DIR / "outputs" / "temperature_mlp.pth",
    device="cpu",
)

# Load test dataset
with np.load(BASE_DIR / "data" / "heat_dataset.npz") as data:
    X = data["inputs"].astype(np.float32)
    y = data["targets"].astype(np.float32).reshape(-1, 1)

# Reproduce Day 3 test split
np.random.seed(42)
indices = np.random.permutation(len(X))
test_idx = indices[int(0.8 * len(X)):]

X_test = torch.from_numpy(X[test_idx])
y_test = y[test_idx]

# Generate predictions
with torch.no_grad():
    predictions = model(X_test).numpy()

predictions = (predictions * target_std + target_mean).flatten()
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
plt.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
if os.environ.get("MPLBACKEND", "").lower() != "agg":
    plt.show()
plt.close()

# Plot prediction errors
errors = predictions - actual

plt.figure(figsize=(8, 6))
plt.hist(errors, bins=40, edgecolor="black")
plt.xlabel("Prediction Error (K)")
plt.ylabel("Frequency")
plt.title("AeroTwin: Prediction Error Distribution")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "prediction_errors.png", dpi=150)
if os.environ.get("MPLBACKEND", "").lower() != "agg":
    plt.show()
plt.close()

print("Visualization completed successfully!")
