import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ===============================
# CONFIG
# ===============================
DATA_PATH = "data/processed/ids_fri_thu_binary.csv"
MODEL_PATH = "models/ids_torch_fri_thu.pt"
BATCH_SIZE = 256
FGSM_EPS = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================
# MODEL (UNCHANGED)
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
print("Loading merged dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Label"]).values
y = df["Label"].values

X = StandardScaler().fit_transform(X)

dataset = TensorDataset(
    torch.tensor(X, dtype=torch.float32),
    torch.tensor(y, dtype=torch.long)
)

loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# ===============================
# LOAD MODEL
# ===============================
model = IDSNet(X.shape[1]).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

criterion = nn.CrossEntropyLoss()

# ===============================
# HOOKS
# ===============================
activations = {}
gradients = {}

def forward_hook(name):
    def hook(module, inp, out):
        activations[name] = out
    return hook

def backward_hook(name):
    def hook(module, grad_input, grad_output):
        gradients[name] = grad_output[0]
    return hook

for name, layer in model.named_modules():
    if isinstance(layer, nn.Linear):
        layer.register_forward_hook(forward_hook(name))
        layer.register_full_backward_hook(backward_hook(name))

# ===============================
# ANALYSIS FUNCTION (FIXED)
# ===============================
def analyze(adversarial=False):
    entropy_list = []
    grad_list = []

    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        # CRITICAL FIX: force gradient tracking
        xb.requires_grad_(True)

        activations.clear()
        gradients.clear()

        # Forward
        outputs = model(xb)
        loss = criterion(outputs, yb)

        # FGSM only if adversarial
        if adversarial:
            loss.backward(retain_graph=True)
            xb_adv = fgsm_attack(xb, xb.grad, FGSM_EPS)
            xb_adv = torch.clamp(xb_adv, -5, 5)

            activations.clear()
            gradients.clear()

            outputs = model(xb_adv)
            loss = criterion(outputs, yb)

        # Always backprop once for gradient extraction
        model.zero_grad(set_to_none=True)
        loss.backward()

        for a in activations.values():
            entropy_list.append(activation_entropy(a.detach()))

        for g in gradients.values():
            grad_list.append(g.detach().norm().item())

    return np.array(entropy_list), np.array(grad_list)

# ===============================
# RUN ANALYSIS
# ===============================
clean_entropy, clean_grad = analyze(adversarial=False)
fgsm_entropy, fgsm_grad = analyze(adversarial=True)

# ===============================
# SAVE RESULTS
# ===============================
np.save("results/clean_entropy_fri_thu.npy", clean_entropy)
np.save("results/fgsm_entropy_fri_thu.npy", fgsm_entropy)
np.save("results/clean_grad_fri_thu.npy", clean_grad)
np.save("results/fgsm_grad_fri_thu.npy", fgsm_grad)

# ===============================
# PRINT RESULTS (COPY-READY)
# ===============================
print("\n=== MERGED DATASET (FRIDAY + THURSDAY) ===\n")

print(f"Clean Entropy  | mean={clean_entropy.mean():.6f} std={clean_entropy.std():.6f}")
print(f"FGSM Entropy   | mean={fgsm_entropy.mean():.6f} std={fgsm_entropy.std():.6f}\n")

print(f"Clean Gradient | mean={clean_grad.mean():.6e} std={clean_grad.std():.6e}")
print(f"FGSM Gradient  | mean={fgsm_grad.mean():.6e} std={fgsm_grad.std():.6e}")

print("\nSaved merged entropy & gradient results to /results/")
