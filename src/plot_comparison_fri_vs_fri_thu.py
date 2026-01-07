import numpy as np
import matplotlib.pyplot as plt

# Friday-only
ce_f = np.load("results/clean_layer_entropy.npy")
fg_f = np.load("results/fgsm_layer_entropy.npy")
cg_f = np.load("results/clean_layer_grad.npy")
fg_g = np.load("results/fgsm_layer_grad.npy")

# Friday + Thursday
ce_ft = np.load("results/clean_entropy_fri_thu.npy")
fg_ft = np.load("results/fgsm_entropy_fri_thu.npy")
cg_ft = np.load("results/clean_grad_fri_thu.npy")
fg_gt = np.load("results/fgsm_grad_fri_thu.npy")

# ===============================
# ENTROPY COMPARISON
# ===============================
plt.figure()
plt.boxplot(
    [ce_f, fg_f, ce_ft, fg_ft],
    labels=["Clean Fri", "FGSM Fri", "Clean Fri+Thu", "FGSM Fri+Thu"]
)
plt.ylabel("Activation Entropy")
plt.title("Entropy Robustness Across Datasets")
plt.grid(True)
plt.savefig("results/entropy_comparison.png", dpi=300)
plt.show()

# ===============================
# GRADIENT COMPARISON
# ===============================
plt.figure()
plt.boxplot(
    [cg_f, fg_g, cg_ft, fg_gt],
    labels=["Clean Fri", "FGSM Fri", "Clean Fri+Thu", "FGSM Fri+Thu"]
)
plt.yscale("log")
plt.ylabel("Gradient Norm")
plt.title("Gradient Amplification Consistency")
plt.grid(True)
plt.savefig("results/gradient_comparison.png", dpi=300)
plt.show()
