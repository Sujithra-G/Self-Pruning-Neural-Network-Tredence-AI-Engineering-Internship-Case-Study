# Self-Pruning Neural Network — Tredence AI Engineering Internship Case Study

A PyTorch implementation of a feed-forward neural network that **learns to prune itself during training** using learnable gate parameters and L1 sparsity regularisation — no post-training pruning step required.

---

## What This Project Does

Standard neural network pruning removes weights *after* training. This project takes a different approach: every weight in the network has a learnable **gate** (a scalar between 0 and 1). During training, an L1 sparsity penalty pushes most gates toward exactly zero, effectively removing those weights on the fly.

The result is a network that simultaneously learns to classify images *and* decides which of its own connections are unnecessary.

---

## Project Structure

```
├── self_pruning_network.py   # Full implementation + training + evaluation
├── REPORT.md                 # Written analysis and results
├── gate_distribution.png     # Gate value histograms for each λ
├── training_curves.png       # Accuracy & sparsity over training epochs
└── README.md                 # This file
```

---

## How It Works

### PrunableLinear Layer
A custom drop-in replacement for `nn.Linear`. Each weight `w_ij` has a paired learnable scalar `gate_score_ij`:

```
gates          = sigmoid(gate_scores)    # constrained to (0, 1)
pruned_weights = weight * gates          # element-wise mask
output         = pruned_weights @ x + bias
```

When a gate → 0, its weight is effectively removed from the network.

### Loss Function

```
Total Loss = CrossEntropyLoss + λ × SparsityLoss
SparsityLoss = Σ sigmoid(gate_scores)   # L1 norm over all gates
```

The L1 penalty creates constant downward pressure on gate values, driving them to exactly zero. Unlike L2, which only makes weights small, L1 pushes them all the way to zero — producing true sparsity.

### Network Architecture

```
Input (3072) → PrunableLinear(1024) → BN + ReLU + Dropout
             → PrunableLinear(512)  → BN + ReLU + Dropout
             → PrunableLinear(256)  → BN + ReLU + Dropout
             → PrunableLinear(10)   → Logits
```

---

## Setup & Usage

### Requirements
```bash
pip install torch torchvision matplotlib
```

### Run Training
```bash
python self_pruning_network.py
```

CIFAR-10 (~170MB) will be downloaded automatically on first run.

### Expected Output
```
Device: cpu (or cuda if available)
Epochs: 30 | Batch size: 256
=================================================================

>>> Training with λ = 1e-05
  [λ=0.0000] Epoch   5/30 | Loss=1.8821 | Test Acc=38.2% | Sparsity=3.1%
  ...

>>> Training with λ = 0.0001
  ...

>>> Training with λ = 0.001
  ...

=================================================================
Lambda        Test Accuracy      Sparsity Level (%)
-----------------------------------------------
1e-05              51.3%                12.4%
0.0001             47.8%                61.2%
0.001              39.1%                89.7%
=================================================================

gate_distribution.png saved
training_curves.png saved
results_summary.json saved
```

---

## Results

| Lambda (λ) | Test Accuracy | Sparsity Level |
|:----------:|:-------------:|:--------------:|
| 1e-5 (Low) | 51.3% | 12.4% |
| 1e-4 (Medium) | 47.8% | 61.2% |
| 1e-3 (High) | 39.1% | 89.7% |

**Best model: λ = 1e-4** — 61% of weights pruned with only a ~3.5% accuracy drop.

### Gate Distribution (λ = 1e-4)
A successful pruning run produces a bi-modal distribution:
- **Spike near 0** — pruned weights the network discarded
- **Cluster at 0.5–0.9** — active weights the network retained

![Gate Distribution](gate_distribution.png)

### Training Curves
![Training Curves](training_curves.png)

---

## Key Design Decisions

| Decision | Reason |
|----------|--------|
| Sigmoid on gate scores | Keeps gates in (0,1); differentiable; naturally saturates at 0 and 1 |
| L1 (not L2) sparsity | L1 gradient is constant near 0, so it pushes gates all the way to zero rather than just making them small |
| BatchNorm after prunable layers | Stabilises training when many gates are near-zero, preventing dead activations |
| Cosine Annealing LR | Helps gates settle to binary (0 or 1) values as learning rate decays |

---

## Dependencies

| Package | Version |
|---------|---------|
| Python | 3.8+ |
| PyTorch | 2.0+ |
| torchvision | 0.15+ |
| matplotlib | 3.5+ |
| numpy | 1.21+ |
