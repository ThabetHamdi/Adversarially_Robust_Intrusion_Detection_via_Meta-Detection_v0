import os
import sys

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# Allow importing from project root when executing this file directly.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing import load_and_clean
from models.mlp_torch import MLP
from fgsm_attack import fgsm_attack
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

# --- Load dataset ---
X, y = load_and_clean("data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# --- Load trained MLP ---
model = MLP(input_dim=X_test.shape[1])
model.load_state_dict(torch.load("models/mlp_baseline.pt", map_location="cpu"))
model.eval()

loss_fn = torch.nn.CrossEntropyLoss()

# --- Function: extract latent layer ---
def get_latent(model, x):
    # Extract the second hidden layer (64-dim) from the Sequential model
    with torch.no_grad():
        x1 = model.net[0](x)  # Linear(input_dim, 128)
        x1 = model.net[1](x1)  # ReLU
        x2 = model.net[2](x1)  # Linear(128, 64)
        x2 = model.net[3](x2)  # ReLU
    return x2

# --- Functions for features ---
def compute_entropy(logits):
    probs = F.softmax(logits, dim=1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=1)
    return entropy.detach().numpy()

def gradient_norm(model, x, y, loss_fn):
    x_grad = x.clone().detach().requires_grad_(True)
    logits = model(x_grad)
    loss = loss_fn(logits, y)
    model.zero_grad()
    loss.backward()
    grad_norm = x_grad.grad.norm(p=2, dim=1)
    return grad_norm.detach().numpy()

def latent_distance(x1, x2):
    return torch.norm(x1 - x2, dim=1).detach().numpy()

# --- Baseline clean accuracy ---
with torch.no_grad():
    logits = model(X_test)
    preds = logits.argmax(1)
    clean_acc = (preds == y_test).float().mean().item()

# --- Sweep FGSM epsilons ---
epsilons = [0.01, 0.05, 0.1, 0.2, 0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]
ids_acc = []
detector_acc = []

# Precompute clean features
latent_clean = get_latent(model, X_test)
entropy_clean = compute_entropy(model(X_test))
grad_clean = gradient_norm(model, X_test, y_test, loss_fn)

for eps in epsilons:
    # FGSM attack
    X_adv = fgsm_attack(model, loss_fn, X_test, y_test, epsilon=eps)
    
    # IDS accuracy
    with torch.no_grad():
        logits_adv = model(X_adv)
        preds_adv = logits_adv.argmax(1)
        acc = (preds_adv == y_test).float().mean().item()
        ids_acc.append(acc)
    
    # Meta-detector features
    latent_adv = get_latent(model, X_adv)
    entropy_adv = compute_entropy(logits_adv)
    grad_adv = gradient_norm(model, X_adv, y_test, loss_fn)
    latent_dist = latent_distance(latent_clean, latent_adv)
    
    # Stack features for detector
    X_features = np.vstack([
        np.concatenate([entropy_clean, entropy_adv]),
        np.concatenate([grad_clean, grad_adv]),
        np.concatenate([np.zeros_like(latent_dist), latent_dist])
    ]).T
    
    y_labels = np.concatenate([
        np.zeros(len(entropy_clean)),  # clean
        np.ones(len(entropy_adv))      # adversarial
    ])
    
    # Train Logistic Regression detector
    detector = LogisticRegression(max_iter=500)
    detector.fit(X_features, y_labels)
    y_pred = detector.predict(X_features)
    detector_acc.append(accuracy_score(y_labels, y_pred))

# --- Print final results ---
print("\n--- Full Comparison Results ---")
print("Epsilon | IDS Accuracy | Meta-Detector Accuracy")
for i, eps in enumerate(epsilons):
    print(f"{eps:.2f}    | {ids_acc[i]:.4f}       | {detector_acc[i]:.4f}")

# --- Plot full comparison graph ---
plt.figure(figsize=(8,5))
plt.plot(epsilons, [clean_acc]*len(epsilons), marker='o', label="IDS Clean")
plt.plot(epsilons, ids_acc, marker='o', label="IDS FGSM")
plt.plot(epsilons, detector_acc, marker='o', label="Meta-Detector")
plt.xlabel("FGSM Epsilon")
plt.ylabel("Accuracy")
plt.title("IDS vs FGSM vs Meta-Detector Accuracy")
plt.grid(True)
plt.legend()
plt.show()
