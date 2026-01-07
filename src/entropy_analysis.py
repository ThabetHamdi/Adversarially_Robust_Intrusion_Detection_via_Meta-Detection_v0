import os
import sys

import torch
import torch.nn.functional as F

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

# --- Compute entropy ---
def compute_entropy(logits):
    probs = F.softmax(logits, dim=1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=1)  # small epsilon to avoid log(0)
    return entropy

entropy_clean = compute_entropy(model(X_test)).detach().numpy()
entropy_adv   = compute_entropy(model(X_adv)).detach().numpy()

# --- Plot ---
plt.figure(figsize=(8,5))
plt.hist(entropy_clean, bins=50, alpha=0.6, label="Clean")
plt.hist(entropy_adv, bins=50, alpha=0.6, label=f"FGSM ε={epsilon}")
plt.xlabel("Prediction Entropy")
plt.ylabel("Number of Samples")
plt.title("Entropy Distribution: Clean vs Adversarial")
plt.legend()
plt.show()

# --- Print stats ---
print("Mean Entropy (Clean):", entropy_clean.mean())
print("Mean Entropy (FGSM):", entropy_adv.mean())
