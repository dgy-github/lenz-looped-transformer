"""
Generate publication-quality figures for the Lenz-Looped Transformer paper.
Reads results.json and outputs:
  - fig1_stability_and_extrapolation.png (2-panel: ID Overthinking + OOD Depth Extrapolation)
  - fig2_latent_dynamics.png (3-panel: Hidden Norm, Oscillation Index, Effective Rank)
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 200,
    })


STYLES = {
    "baseline": {"label": "Standard Looped (Baseline)", "color": "#D62728", "ls": "--", "lw": 2.0},
    "active_gate": {"label": "Active Meta-Gate (Learned Observer)", "color": "#FF7F0E", "ls": "-.", "lw": 2.0},
    "lenz": {"label": "Lenz-Looped (Ours: Passive Inductive Field)", "color": "#1F77B4", "ls": "-", "lw": 2.5},
}


def plot_band(ax, x, mean, std, style):
    mean = np.array(mean)
    std = np.array(std)
    ax.plot(x, mean, label=style["label"], color=style["color"], linestyle=style["ls"], linewidth=style["lw"])
    ax.fill_between(x, mean - std, mean + std, color=style["color"], alpha=0.14)


def main():
    setup_style()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    max_loops = len(data["baseline"]["id_acc_mean"])
    x = np.arange(1, max_loops + 1)

    # ------------------------------------------------------------------
    # Figure 1: Overthinking Stability (ID) & Depth Extrapolation (OOD)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)

    # Panel A: ID Overthinking Stability
    ax = axes[0]
    for mode in ["baseline", "active_gate", "lenz"]:
        plot_band(ax, x, data[mode]["id_acc_mean"], data[mode]["id_acc_std"], STYLES[mode])
    ax.axvline(6, color="#555555", linestyle=":", linewidth=1.4, label=r"$T_{\mathrm{train}} = 6$")
    ax.set_title("(a) Overthinking Stability (Clean, 4-Sink Graphs)", fontweight="bold")
    ax.set_xlabel("Test-Time Loop Iterations ($T$)")
    ax.set_ylabel("Node Sink Accuracy")
    ax.set_ylim(0.55, 1.03)
    ax.set_xlim(1, max_loops)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: Perturbed-Loop Passivity Stress Test
    ax = axes[1]
    for mode in ["baseline", "active_gate", "lenz"]:
        plot_band(ax, x, data[mode]["ood_deep_acc_mean"], data[mode]["ood_deep_acc_std"], STYLES[mode])
    ax.axvline(6, color="#555555", linestyle=":", linewidth=1.4, label=r"$T_{\mathrm{train}} = 6$")
    ax.set_title(r"(b) Perturbed-Loop Stability (Step Noise $\sigma = 1.5$)", fontweight="bold")
    ax.set_xlabel("Test-Time Loop Iterations ($T$)")
    ax.set_ylabel("Node Sink Accuracy (Perturbed)")
    ax.set_ylim(0.35, 1.03)
    ax.set_xlim(1, max_loops)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    fig1_path = os.path.join(out_dir, "fig1_stability_and_extrapolation.png")
    fig.savefig(fig1_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Latent Space Dynamics (Norm, Oscillation, Effective Rank)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), constrained_layout=True)

    # Panel A: Hidden State Norm
    ax = axes[0]
    for mode in ["baseline", "active_gate", "lenz"]:
        plot_band(ax, x, data[mode]["norms_mean"], data[mode]["norms_std"], STYLES[mode])
    ax.axvline(6, color="#555555", linestyle=":", linewidth=1.3)
    ax.set_title("(a) Latent State Norm $\\|h^{(t)}\\|_2$", fontweight="bold")
    ax.set_xlabel("Loop Iteration ($t$)")
    ax.set_ylabel("Mean L2 Norm")
    ax.set_xlim(1, max_loops)

    # Panel B: Latent Step Velocity ||v^(t)||_2 (Marathon Drift vs Passive Convergence)
    ax = axes[1]
    for mode in ["baseline", "active_gate", "lenz"]:
        plot_band(ax, x, data[mode]["oscillations_mean"], data[mode]["oscillations_std"], STYLES[mode])
    ax.axvline(6, color="#555555", linestyle=":", linewidth=1.3)
    ax.set_title("(b) Latent Velocity $\\|v^{(t)}\\|_2$ (Drift vs. Damping)", fontweight="bold")
    ax.set_xlabel("Loop Iteration ($t$)")
    ax.set_ylabel(r"Mean Step Norm $\|h^{(t)} - h^{(t-1)}\|_2$")
    ax.set_xlim(1, max_loops)

    # Panel C: Effective Rank
    ax = axes[2]
    for mode in ["baseline", "active_gate", "lenz"]:
        plot_band(ax, x, data[mode]["eff_ranks_mean"], data[mode]["eff_ranks_std"], STYLES[mode])
    ax.axvline(6, color="#555555", linestyle=":", linewidth=1.3, label=r"$T_{\mathrm{train}} = 6$")
    ax.set_title("(c) Representation Effective Rank", fontweight="bold")
    ax.set_xlabel("Loop Iteration ($t$)")
    ax.set_ylabel("Effective Rank (Higher = Less Collapse)")
    ax.set_xlim(1, max_loops)
    ax.legend(loc="best", frameon=True, framealpha=0.9, fontsize=8.5)

    fig2_path = os.path.join(out_dir, "fig2_latent_dynamics.png")
    fig.savefig(fig2_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", fig1_path)
    print("Saved:", fig2_path)


if __name__ == "__main__":
    main()
