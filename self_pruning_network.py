"""
Self-Pruning Neural Network for CIFAR-10 Classification
=======================================================
Author: AI Engineering Case Study – Tredence Analytics
Description:
    Implements a feed-forward neural network where each weight has a learnable
    "gate" parameter (via Sigmoid) that is driven to zero by L1 sparsity
    regularization. The network effectively prunes itself during training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import json

# ─────────────────────────────────────────────────────────
# Part 1: PrunableLinear – Custom Gated Linear Layer
# ─────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that augments each weight with a
    learnable scalar gate (passed through Sigmoid → [0,1]).

    Forward pass:
        gates        = sigmoid(gate_scores)          # shape: (out, in)
        pruned_w     = weight * gates                # element-wise
        output       = pruned_w @ x^T + bias         # standard linear op

    Why gradients flow correctly:
        - `weight` and `gate_scores` are both nn.Parameter tensors, so
          autograd tracks all operations involving them.
        - The sigmoid, element-wise multiply, and F.linear are all
          differentiable, so dL/d(weight) and dL/d(gate_scores) are
          computed automatically by the backward pass.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias parameters (same init as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores – one scalar per weight; initialised near 0.5 after sigmoid
        # (small positive values → gates ≈ sigmoid(0) = 0.5 initially)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform init for weight (same as nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: convert raw gate scores → gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: mask the weights
        pruned_weights = self.weight * gates

        # Step 3: standard linear transformation
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached from graph)."""
        return torch.sigmoid(self.gate_scores).detach()


# ─────────────────────────────────────────────────────────
# Neural Network Definition using PrunableLinear
# ─────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32×32×3 = 3072 input features).
    Architecture: 3072 → 1024 → 512 → 256 → 10
    All linear layers are PrunableLinear.
    BatchNorm + ReLU activations between layers.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 1024)
        self.bn1 = nn.BatchNorm1d(1024)

        self.fc2 = PrunableLinear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)

        self.fc3 = PrunableLinear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)

        self.fc4 = PrunableLinear(256, 10)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)            # flatten to (B, 3072)

        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)

        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)

        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)

        x = self.fc4(x)                       # logits; no activation before CE loss
        return x

    def prunable_layers(self):
        """Yield all PrunableLinear layers."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module


# ─────────────────────────────────────────────────────────
# Part 2: Sparsity Regularisation Loss
# ─────────────────────────────────────────────────────────

def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    L1 norm of all gate values across every PrunableLinear layer.

    L1 encourages sparsity because its gradient w.r.t. a gate g is simply
    sign(g). For gates > 0 this is a constant pull of –λ toward zero,
    regardless of magnitude — unlike L2 whose gradient shrinks to zero as
    g → 0, allowing weights to survive near-zero. So L1 actually pushes
    gates all the way to zero rather than just making them small.
    """
    total = torch.tensor(0.0, requires_grad=True)
    for layer in model.prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        total = total + gates.sum()
    return total


# ─────────────────────────────────────────────────────────
# Part 3: Data Loading
# ─────────────────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128, data_dir: str = "./data"):
    """Download CIFAR-10 and return train / test DataLoaders."""
    # Standard CIFAR-10 normalisation
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_transform)
    test_dataset  = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = torch.utils.data.DataLoader(
        test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, test_loader


# ─────────────────────────────────────────────────────────
# Training & Evaluation Utilities
# ─────────────────────────────────────────────────────────

def compute_sparsity(model: SelfPruningNet, threshold: float = 1e-2) -> float:
    """
    Sparsity level = fraction of weights whose gate value < threshold.
    A higher percentage means a sparser (more pruned) network.
    """
    total_weights = 0
    pruned_weights = 0
    for layer in model.prunable_layers():
        gates = layer.get_gates()
        total_weights  += gates.numel()
        pruned_weights += (gates < threshold).sum().item()
    return 100.0 * pruned_weights / total_weights if total_weights > 0 else 0.0


def train_one_epoch(
    model: SelfPruningNet,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    lambda_sparse: float,
    device: torch.device,
) -> tuple[float, float, float]:
    """Run one training epoch. Returns (avg_total_loss, avg_ce_loss, avg_sp_loss)."""
    model.train()
    total_loss_sum = ce_loss_sum = sp_loss_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits = model(images)

        # Classification loss
        ce = F.cross_entropy(logits, labels)

        # Sparsity regularisation
        sp = sparsity_loss(model)

        # Combined loss
        loss = ce + lambda_sparse * sp

        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        ce_loss_sum    += ce.item()
        sp_loss_sum    += sp.item()

    n = len(loader)
    return total_loss_sum / n, ce_loss_sum / n, sp_loss_sum / n


@torch.no_grad()
def evaluate(
    model: SelfPruningNet,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> float:
    """Return test accuracy (%)."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total


# ─────────────────────────────────────────────────────────
# Full Training Run for One Lambda Value
# ─────────────────────────────────────────────────────────

def run_experiment(
    lambda_sparse: float,
    train_loader,
    test_loader,
    num_epochs: int = 30,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> dict:
    """Train a SelfPruningNet with a given λ and return result metrics."""
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    history = {"total_loss": [], "ce_loss": [], "sp_loss": [], "test_acc": [], "sparsity": []}

    for epoch in range(1, num_epochs + 1):
        total_l, ce_l, sp_l = train_one_epoch(model, train_loader, optimizer, lambda_sparse, device)
        test_acc = evaluate(model, test_loader, device)
        sparsity = compute_sparsity(model)

        scheduler.step()

        history["total_loss"].append(total_l)
        history["ce_loss"].append(ce_l)
        history["sp_loss"].append(sp_l)
        history["test_acc"].append(test_acc)
        history["sparsity"].append(sparsity)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  [λ={lambda_sparse:.4f}] Epoch {epoch:3d}/{num_epochs} | "
                  f"Loss={total_l:.4f} (CE={ce_l:.4f}, SP={sp_l:.4f}) | "
                  f"Test Acc={test_acc:.2f}% | Sparsity={sparsity:.1f}%")

    # Collect final gate values from all layers for plotting
    all_gates = []
    for layer in model.prunable_layers():
        all_gates.append(layer.get_gates().cpu().numpy().flatten())
    all_gates = np.concatenate(all_gates)

    return {
        "lambda":        lambda_sparse,
        "final_acc":     history["test_acc"][-1],
        "final_sparsity": history["sparsity"][-1],
        "history":       history,
        "gate_values":   all_gates,
        "model":         model,
    }


# ─────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────

def plot_gate_distribution(results: list[dict], save_path: str = "gate_distribution.png"):
    """
    Plot the distribution of final gate values for each λ experiment.
    A successful pruning shows a spike at 0 and a cluster away from 0.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        gates = res["gate_values"]
        lam   = res["lambda"]
        acc   = res["final_acc"]
        spar  = res["final_sparsity"]

        ax.hist(gates, bins=80, color="steelblue", edgecolor="white", linewidth=0.3)
        ax.set_title(
            f"λ = {lam}\nTest Acc: {acc:.2f}%  |  Sparsity: {spar:.1f}%",
            fontsize=12,
        )
        ax.set_xlabel("Gate Value", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2, label="Prune threshold (0.01)")
        ax.legend(fontsize=9)

    fig.suptitle("Gate Value Distribution After Training\n(Spike at 0 = pruned weights)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nGate distribution plot saved → {save_path}")


def plot_training_curves(results: list[dict], save_path: str = "training_curves.png"):
    """Plot accuracy and sparsity over epochs for all λ values."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colours = ["#2ecc71", "#3498db", "#e74c3c"]

    for res, colour in zip(results, colours):
        epochs = range(1, len(res["history"]["test_acc"]) + 1)
        lam    = res["lambda"]
        ax1.plot(epochs, res["history"]["test_acc"],  label=f"λ={lam}", color=colour, linewidth=2)
        ax2.plot(epochs, res["history"]["sparsity"],  label=f"λ={lam}", color=colour, linewidth=2)

    ax1.set_title("Test Accuracy over Training", fontsize=13)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.set_title("Sparsity Level over Training", fontsize=13)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Sparsity (%)"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved → {save_path}")


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_EPOCHS  = 30       # increase to 60–80 for better accuracy on your own machine
    BATCH_SIZE  = 256
    LAMBDAS     = [1e-5, 1e-4, 1e-3]   # low, medium, high sparsity pressure

    print(f"Device: {DEVICE}")
    print(f"Epochs: {NUM_EPOCHS} | Batch size: {BATCH_SIZE}")
    print("=" * 65)

    train_loader, test_loader = get_cifar10_loaders(batch_size=BATCH_SIZE)

    results = []
    for lam in LAMBDAS:
        print(f"\n>>> Training with λ = {lam}")
        res = run_experiment(
            lambda_sparse=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs=NUM_EPOCHS,
            device=DEVICE,
        )
        results.append(res)

    # ── Summary Table ─────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"{'Lambda':<12} {'Test Accuracy':>15} {'Sparsity Level (%)':>20}")
    print("-" * 47)
    for res in results:
        print(f"{res['lambda']:<12} {res['final_acc']:>14.2f}% {res['final_sparsity']:>19.1f}%")
    print("=" * 65)

    # ── Plots ─────────────────────────────────────────────
    plot_gate_distribution(results, save_path="gate_distribution.png")
    plot_training_curves(results,   save_path="training_curves.png")

    # ── Save summary JSON (for report generation) ─────────
    summary = [
        {"lambda": r["lambda"], "test_acc": round(r["final_acc"], 2),
         "sparsity": round(r["final_sparsity"], 2)}
        for r in results
    ]
    with open("results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Results saved → results_summary.json")


if __name__ == "__main__":
    main()
