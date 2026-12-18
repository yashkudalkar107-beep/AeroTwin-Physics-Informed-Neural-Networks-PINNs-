
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from scientific_ml.model import TemperatureMLP
except ImportError:  # Support running directly as `python scientific_ml/train_mlp.py`
    from model import TemperatureMLP

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Load synthetic temperature dataset
DATA_PATH = Path(__file__).resolve().parent / "data" / "heat_dataset.npz"

with np.load(DATA_PATH) as data:
    print("Available dataset keys:", data.files)
    X = data["inputs"].astype(np.float32)
    y = data["targets"].astype(np.float32).reshape(-1, 1)

# Input: x, y, z, t
# Output: temperature
assert X.ndim == 2 and X.shape[1] == 4
assert len(X) == len(y)

# Normalize target temperature for stable training
target_mean = y.mean()
target_std = y.std() + 1e-8
y_scaled = (y - target_mean) / target_std

# Split into training and testing sets
indices = np.random.permutation(len(X))
split = int(0.8 * len(indices))

train_idx = indices[:split]
test_idx = indices[split:]

X_train = torch.from_numpy(X[train_idx])
y_train = torch.from_numpy(y_scaled[train_idx])

X_test = torch.from_numpy(X[test_idx])
y_test = torch.from_numpy(y_scaled[test_idx])

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=256,
    shuffle=True
)

model = TemperatureMLP(in_features=4, hidden_dim=64, num_hidden_layers=4, out_features=1)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Train neural network
epochs = 100

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for inputs, targets in train_loader:
        optimizer.zero_grad()

        predictions = model(inputs)
        loss = criterion(predictions, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(inputs)

    if (epoch + 1) % 10 == 0:
        avg_loss = total_loss / len(X_train)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")

# Evaluate on unseen test data
model.eval()

with torch.no_grad():
    predictions_scaled = model(X_test)
    predictions = predictions_scaled * target_std + target_mean
    actual = y_test * target_std + target_mean

    test_mae = torch.mean(torch.abs(predictions - actual))
    test_rmse = torch.sqrt(torch.mean((predictions - actual) ** 2))

print(f"Test MAE: {test_mae.item():.4f}")
print(f"Test RMSE: {test_rmse.item():.4f}")

# Save trained model
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "target_mean": float(target_mean),
    "target_std": float(target_std),
    "model_config": {
        "in_features": model.in_features,
        "hidden_dim": model.hidden_dim,
        "num_hidden_layers": model.num_hidden_layers,
        "out_features": model.out_features,
    },
}, OUTPUT_DIR / "temperature_mlp.pth")

print("Model saved successfully!")
