
from pathlib import Path
import numpy as np
import torch
from torch import nn

torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "heat_dataset.npz"
MODEL_PATH = BASE_DIR / "outputs" / "temperature_mlp.pth"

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

# Load dataset
with np.load(DATA_PATH) as data:
    X = data["inputs"].astype(np.float32)
    y = data["targets"].astype(np.float32).reshape(-1, 1)

# Load trained model
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model = TemperatureMLP()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Recreate the test split
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
test_idx = indices[split:]

X_test = torch.from_numpy(X[test_idx])
y_test = torch.from_numpy(y[test_idx])

target_mean = checkpoint["target_mean"]
target_std = checkpoint["target_std"]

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
