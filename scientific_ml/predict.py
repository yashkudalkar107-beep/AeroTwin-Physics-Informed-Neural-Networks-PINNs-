
from pathlib import Path

import torch
from torch import nn


# Same architecture used during Day 3 training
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


# Load the saved model checkpoint
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "outputs"
    / "temperature_mlp.pth"
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model = TemperatureMLP()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Example coordinates: x, y, z, time
sample = torch.tensor(
    [[0.5, 0.5, 0.5, 0.2]],
    dtype=torch.float32
)

# Predict temperature
with torch.no_grad():
    prediction_scaled = model(sample)

prediction = (
    prediction_scaled * checkpoint["target_std"]
    + checkpoint["target_mean"]
)

print(f"Predicted temperature: {prediction.item():.4f} K")
