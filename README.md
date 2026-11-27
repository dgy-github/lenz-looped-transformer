# Lenz-Looped Transformers

**Preventing Latent Drift, Limit Cycles, and Meta-Observer Collapse in Looped Transformers via Passive Inductive Fields**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

> **Full Paper:** [PAPER.md](PAPER.md)

---

## Motivation

With frontier models like **GLM-5.4** bringing **Looped Transformers** (weight-shared recurrent depth) into mainstream use, a key open question is what happens when you unroll latent reasoning loops **far beyond training depth** ($T_{\text{test}} \gg T_{\text{train}}$):

1. **Standard Looped Transformers** suffer from runaway radial latent drift ($\|h^{(t)}\|_2 \propto t$) and effective-rank collapse ("marathon overthinking").
2. **Active Meta-Observers** (learned per-dimension halting/gating networks) suffer from **Observer Collapse** out-of-distribution—yielding even worse rank collapse and higher variance at $T = 64$.

Inspired by **Lenz's Law** in electromagnetism, **Lenz-Looped Transformers** replace the active learned judge with a strictly **passive inductive field** in latent space (**zero extra learned parameters**, $O(d)$ per token):
* **Radial Back-EMF Containment (Meissner Barrier):** Zero interference inside the equilibrium shell; steep passive damping against unbounded radial flux expansion outside it.
* **AC Eddy-Current Damping + Skew-Symmetric Magnetic Steering:** Strictly inactive during steady forward reasoning ("DC current"); activates passively on cross-step velocity reversals ("AC limit cycles") to damp oscillation and deflect momentum orthogonally without destroying norm.

---

## Key Results ($T_{\text{train}} = 6 \to T_{\text{test}} = 64$, 3 Seeds)

| Model | $T=16$ Acc | $T=32$ Acc | $T=64$ Acc | $T=64$ Perturbed Acc | $T=64$ Norm $\downarrow$ | $T=64$ Velocity $\downarrow$ | $T=64$ Eff. Rank $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Looped (Baseline)** | 98.3% | 80.6% | 66.6% | 44.4% | 759.8 | 13.37 | 4.67 |
| **Active Meta-Gate (Observer)** | 98.0% | 83.7% | 70.0% | 52.9% | 790.0 | 14.03 | 4.36 |
| **Lenz-Looped (Ours)** | **100.0%** | **98.4%** (+17.8) | **90.6%** (+24.0) | **54.3%** (+9.9) | **86.1** (8.8$\times\downarrow$) | **0.34** (39.3$\times\downarrow$) | **7.25** |

### Figure 1: Overthinking Stability & Perturbed-Loop Stress Test
![Overthinking Stability and Perturbed-Loop Stability](fig1_stability_and_extrapolation.png)

### Figure 2: Latent Space Dynamics (Norm Containment, Velocity Damping & Rank Preservation)
![Latent Space Dynamics](fig2_latent_dynamics.png)

---

## Reproduce in ~5 Minutes (CPU)

```bash
pip install -r requirements.txt
python run_experiment.py
python plot_results.py
```

## Repository Structure

* [`PAPER.md`](PAPER.md) — Full write-up with mathematical formulation, passivity analysis, ablations, and limitations.
* [`run_experiment.py`](run_experiment.py) — Self-contained PyTorch implementation of `LenzInductiveField` and the 3-seed benchmark.
* [`plot_results.py`](plot_results.py) — Publication-quality figure generator.
* [`results.json`](results.json) — Raw 3-seed evaluation metrics across $T = 1 \dots 64$.
