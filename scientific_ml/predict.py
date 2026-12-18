"""Run single-point temperature inference using the saved TemperatureMLP checkpoint."""

from pathlib import Path

import torch

try:
    from scientific_ml.model import load_temperature_checkpoint
except ImportError:  # Support running directly as `python scientific_ml/predict.py`
    from model import load_temperature_checkpoint

# Load the saved model checkpoint
MODEL_PATH = Path(__file__).resolve().parent / "outputs" / "temperature_mlp.pth"
model, target_mean, target_std = load_temperature_checkpoint(MODEL_PATH, device="cpu")

# Example coordinates: x, y, z, time
sample = torch.tensor([[0.5, 0.5, 0.5, 0.2]], dtype=torch.float32)

# Predict temperature
with torch.no_grad():
    prediction_scaled = model(sample)

prediction = prediction_scaled * target_std + target_mean

print(f"Predicted temperature: {prediction.item():.4f} K")
