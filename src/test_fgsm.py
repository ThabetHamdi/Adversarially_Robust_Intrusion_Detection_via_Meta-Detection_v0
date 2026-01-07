import os
import sys

import torch

# Allow importing from project root when executing this file directly.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing import load_and_clean
from models.mlp_torch import MLP
from fgsm_attack import fgsm_attack
from sklearn.model_selection import train_test_split

# Load data
X, y = load_and_clean("data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# Load model
model = MLP(input_dim=X_test.shape[1])
model.load_state_dict(
    torch.load("models/mlp_baseline.pt", map_location="cpu")
)
model.eval()

loss_fn = torch.nn.CrossEntropyLoss()

# Clean accuracy
with torch.no_grad():
    clean_preds = model(X_test).argmax(1)
    clean_acc = (clean_preds == y_test).float().mean()

epsilons = [0.01, 0.05, 0.1, 0.2, 0.3]

for eps in epsilons:
    X_adv = fgsm_attack(model, loss_fn, X_test, y_test, epsilon=eps)

    with torch.no_grad():
        adv_preds = model(X_adv).argmax(1)
        adv_acc = (adv_preds == y_test).float().mean()

    print(f"Epsilon={eps:.2f} | FGSM Accuracy={adv_acc.item():.4f}")

print("Clean Accuracy:", clean_acc.item())
print("FGSM Accuracy:", adv_acc.item())
print("First layer weight mean:", model.net[0].weight.mean().item())
