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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
import matplotlib.pyplot as plt

# --- Load dataset ---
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

loss_fn = torch.nn.CrossEntropyLoss()

# --- Generate adversarial samples ---
epsilons = [0.01, 0.05, 0.10, 0.20, 0.30]
adv_dict = {}

for eps in epsilons:
    X_adv = fgsm_attack(model, loss_fn, X_test, y_test, epsilon=eps)
    adv_dict[eps] = X_adv

# --- Function to compute entropy ---
def compute_entropy(logits):
    probs = F.softmax(logits, dim=1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=1)
    return entropy.detach().numpy()

# --- Function to compute gradient norm ---
def gradient_norm(model, x, y, loss_fn):
    x_grad = x.clone().detach().requires_grad_(True)
    logits = model(x_grad)
    loss = loss_fn(logits, y)
    model.zero_grad()
    loss.backward()
    grad_norm = x_grad.grad.norm(p=2, dim=1)
    return grad_norm.detach().numpy()

# --- Prepare detector dataset ---
def prepare_detector_features(X_input):
    logits = model(X_input)
    entropy = compute_entropy(logits)
    grad = gradient_norm(model, X_input, y_test, loss_fn)
    features = np.stack([entropy, grad], axis=1)
    return features

# Features for clean samples
features_clean = prepare_detector_features(X_test)
labels_clean = np.zeros(features_clean.shape[0])

# Features for adversarial samples (choose one epsilon for demo, e.g., 0.2)
features_adv = prepare_detector_features(adv_dict[0.2])
labels_adv = np.ones(features_adv.shape[0])

# Combine
X_detector = np.vstack([features_clean, features_adv])
y_detector = np.concatenate([labels_clean, labels_adv])

# --- Train meta-detector ---
detector = LogisticRegression()
detector.fit(X_detector, y_detector)

# --- Evaluate ---
y_pred = detector.predict(X_detector)
acc = accuracy_score(y_detector, y_pred)
auc = roc_auc_score(y_detector, detector.predict_proba(X_detector)[:,1])

print(f"Meta-Detector Accuracy: {acc:.4f}")
print(f"Meta-Detector AUC: {auc:.4f}")

# --- Plot distributions ---
plt.figure(figsize=(8,5))
plt.scatter(features_clean[:,0], features_clean[:,1], alpha=0.3, label="Clean")
plt.scatter(features_adv[:,0], features_adv[:,1], alpha=0.3, label="Adversarial")
plt.xlabel("Prediction Entropy")
plt.ylabel("Gradient L2 Norm")
plt.title("Meta-Detector Feature Space")
plt.legend()
plt.show()
