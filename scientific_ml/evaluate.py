"""Evaluate the trained TemperatureMLP checkpoint on the held-out synthetic test split."""

from pathlib import Path

import numpy as np
import torch

try:
    from scientific_ml.model import load_temperature_checkpoint
except ImportError:  # Support running directly as `python scientific_ml/evaluate.py`
    from model import load_temperature_checkpoint

torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "heat_dataset.npz"
MODEL_PATH = BASE_DIR / "outputs" / "temperature_mlp.pth"

# Load dataset
with np.load(DATA_PATH) as data:
    X = data["inputs"].astype(np.float32)
    y = data["targets"].astype(np.float32).reshape(-1, 1)

# Load trained model
model, target_mean, target_std = load_temperature_checkpoint(MODEL_PATH, device="cpu")

# Recreate the test split
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
test_idx = indices[split:]

X_test = torch.from_numpy(X[test_idx])
y_test = torch.from_numpy(y[test_idx])

# Predict temperatures
with torch.no_grad():
    predictions_scaled = model(X_test)
    predictions = predictions_scaled * target_std + target_mean

# Calculate errors
mae = torch.mean(torch.abs(predictions - y_test))
rmse = torch.sqrt(torch.mean((predictions - y_test) ** 2))

print("Model Evaluation Results")
print(f"Test samples: {len(X_test)}")
print(f"MAE: {mae.item():.4f}")
print(f"RMSE: {rmse.item():.4f}")
