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
import matplotlib.pyplot as plt

# --- Load data ---
X, y = load_and_clean("data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# --- Load trained model ---
model = MLP(input_dim=X_test.shape[1])
model.load_state_dict(torch.load("models/mlp_baseline.pt", map_location="cpu"))
model.eval()

# --- FGSM attack ---
epsilon = 0.2
X_adv = fgsm_attack(model, torch.nn.CrossEntropyLoss(), X_test, y_test, epsilon=epsilon)

# --- Compute gradient norms ---
def gradient_norm(model, x, y, loss_fn):
    x_grad = x.clone().detach().requires_grad_(True)
    logits = model(x_grad)
    loss = loss_fn(logits, y)
    model.zero_grad()
    loss.backward()
    grad_norm = x_grad.grad.norm(p=2, dim=1)  # L2 norm across features
    return grad_norm

loss_fn = torch.nn.CrossEntropyLoss()
grad_norm_clean = gradient_norm(model, X_test, y_test, loss_fn).detach().numpy()
grad_norm_adv   = gradient_norm(model, X_adv, y_test, loss_fn).detach().numpy()

# --- Plot histogram ---
plt.figure(figsize=(8,5))
plt.hist(grad_norm_clean, bins=50, alpha=0.6, label="Clean")
plt.hist(grad_norm_adv, bins=50, alpha=0.6, label=f"FGSM ε={epsilon}")
plt.xlabel("Gradient L2 Norm")
plt.ylabel("Number of Samples")
plt.title("Gradient Norm Distribution: Clean vs Adversarial")
plt.legend()
plt.show()

# --- Print stats ---
print("Mean Gradient Norm (Clean):", grad_norm_clean.mean())
print("Mean Gradient Norm (FGSM):", grad_norm_adv.mean())
