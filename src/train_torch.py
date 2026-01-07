import os
import sys

import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from preprocessing import load_and_clean

# Allow importing from project root when executing this file directly.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.mlp_torch import MLP

# Load data
X, y = load_and_clean("data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=512,
    shuffle=True
)

# Model
model = MLP(input_dim=X_train.shape[1])
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Train
for epoch in range(5):
    total_loss = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch} Loss {total_loss:.4f}")

# Test accuracy
with torch.no_grad():
    preds = model(X_test).argmax(1)
    acc = (preds == y_test).float().mean()
    print("Test Accuracy:", acc.item())
torch.save(model.state_dict(), "model.pt")
torch.save(model.state_dict(), "models/mlp_baseline.pt")
print("Model saved to models/mlp_baseline.pt")
