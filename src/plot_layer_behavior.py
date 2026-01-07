import numpy as np
import matplotlib.pyplot as plt

# ===============================
# LOAD SAVED RESULTS
# ===============================
clean_entropy = np.load("results/clean_layer_entropy.npy")
fgsm_entropy  = np.load("results/fgsm_layer_entropy.npy")

clean_grad = np.load("results/clean_layer_grad.npy")
fgsm_grad  = np.load("results/fgsm_layer_grad.npy")

# ===============================
# PREPARE X AXIS
# ===============================
layers_entropy = np.arange(1, len(clean_entropy) + 1)
layers_grad = np.arange(1, len(clean_grad) + 1)

# ===============================
# PLOT 1: LAYER-WISE ENTROPY
# ===============================
plt.figure(figsize=(8, 5))
plt.plot(layers_entropy, clean_entropy, label="Clean", marker="o")
plt.plot(layers_entropy, fgsm_entropy, label="FGSM", marker="x")

plt.xlabel("Layer Index")
plt.ylabel("Activation Entropy")
plt.title("Layer-wise Activation Entropy (Clean vs FGSM)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/layer_entropy_comparison.png", dpi=300)
plt.show()

# ===============================
# PLOT 2: LAYER-WISE GRADIENT FLOW
# ===============================
plt.figure(figsize=(8, 5))
plt.plot(layers_grad, clean_grad, label="Clean", marker="o")
plt.plot(layers_grad, fgsm_grad, label="FGSM", marker="x")

plt.xlabel("Layer Index")
plt.ylabel("Gradient Norm")
plt.title("Layer-wise Gradient Flow (Clean vs FGSM)")
plt.yscale("log")  # gradient magnitude difference is large
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/layer_gradient_comparison.png", dpi=300)
plt.show()

print("Plots saved in results/:")
print("- layer_entropy_comparison.png")
print("- layer_gradient_comparison.png")
