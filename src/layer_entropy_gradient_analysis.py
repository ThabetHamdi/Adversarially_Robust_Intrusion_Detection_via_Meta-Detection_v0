import os
import sys

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Allow importing from project root when executing this file directly.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ===============================
# CONFIG
# ===============================
RAW_CSV_PATH = "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
MODEL_PATH = "model.pt"
BATCH_SIZE = 256
FGSM_EPS = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================
# MODEL DEFINITION (same as training)
# ===============================
class IDSNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)

# Use same architecture as MLP for consistency
from models.mlp_torch import MLP

# ===============================
# UTILS
# ===============================
def activation_entropy(tensor, bins=30):
    hist = torch.histc(tensor.flatten(), bins=bins)
    prob = hist / hist.sum()
    prob = prob[prob > 0]
    return -(prob * torch.log(prob)).sum().item()

def fgsm_attack(x, grad, eps):
    return x + eps * grad.sign()

# ===============================
# LOAD DATA
# ===============================
print("Loading dataset...")
from preprocessing import load_and_clean
from sklearn.model_selection import train_test_split

X, y = load_and_clean(RAW_CSV_PATH)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

dataset = TensorDataset(X_test, y_test)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# ===============================
# LOAD MODEL
# ===============================
model = MLP(input_dim=X_test.shape[1]).to(DEVICE)
try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
except FileNotFoundError:
    print(f"Model file not found at {MODEL_PATH}, using untrained model for analysis")
model.eval()

criterion = nn.CrossEntropyLoss()

# ===============================
# HOOKS
# ===============================
activations = {}
gradients = {}

def forward_hook(name):
    def hook(module, inp, out):
        activations[name] = out.detach()
    return hook

def backward_hook(name):
    def hook(module, grad_in, grad_out):
        gradients[name] = grad_out[0].detach()
    return hook

for name, layer in model.named_modules():
    if isinstance(layer, nn.Linear):
        layer.register_forward_hook(forward_hook(name))
        layer.register_full_backward_hook(backward_hook(name))

# ===============================
# ANALYSIS
# ===============================
def analyze(adversarial=False):
    entropies = []
    grad_norms = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        x_batch.requires_grad = True

        activations.clear()
        gradients.clear()

        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)

        if adversarial:
            loss.backward(retain_graph=True)
            x_adv = fgsm_attack(x_batch, x_batch.grad, FGSM_EPS)
            x_adv = torch.clamp(x_adv, -5, 5)

            activations.clear()
            gradients.clear()

            outputs = model(x_adv)
            loss = criterion(outputs, y_batch)

        model.zero_grad()
        loss.backward()

        for act in activations.values():
            entropies.append(activation_entropy(act))

        for g in gradients.values():
            grad_norms.append(g.norm().item())

    return np.array(entropies), np.array(grad_norms)

# ===============================
# RUN
# ===============================
clean_entropy, clean_grad = analyze(adversarial=False)
fgsm_entropy, fgsm_grad = analyze(adversarial=True)

# ===============================
# RESULTS
# ===============================
print("\n=== MULTI-LAYER BEHAVIORAL ANALYSIS ===\n")

print(f"Clean Entropy  | mean={clean_entropy.mean():.6f} std={clean_entropy.std():.6f}")
print(f"FGSM Entropy   | mean={fgsm_entropy.mean():.6f} std={fgsm_entropy.std():.6f}\n")

print(f"Clean Gradient | mean={clean_grad.mean():.6e} std={clean_grad.std():.6e}")
print(f"FGSM Gradient  | mean={fgsm_grad.mean():.6e} std={fgsm_grad.std():.6e}")

# ===============================
# SAVE FOR PLOTS
# ===============================
np.save("results/clean_layer_entropy.npy", clean_entropy)
np.save("results/fgsm_layer_entropy.npy", fgsm_entropy)
np.save("results/clean_layer_grad.npy", clean_grad)
np.save("results/fgsm_layer_grad.npy", fgsm_grad)

print("\nSaved layer-wise entropy & gradient data to /results/")
