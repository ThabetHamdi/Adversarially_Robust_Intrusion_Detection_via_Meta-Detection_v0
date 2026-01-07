import torch

def fgsm_attack(model, loss_fn, x, y, epsilon=0.01):
    # Enable gradient on input
    x_adv = x.clone().detach().requires_grad_(True)

    # Forward
    outputs = model(x_adv)
    loss = loss_fn(outputs, y)

    # Backward
    model.zero_grad()
    loss.backward()

    # FGSM perturbation
    perturbation = epsilon * x_adv.grad.sign()
    x_adv = x_adv + perturbation

    return x_adv.detach()
