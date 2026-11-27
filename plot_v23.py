"""Figures for the honest v2 / v3 write-up."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STY = {
    "baseline": ("Standard Looped", "#d62728", "--"),
    "active_gate": ("Active Meta-Gate", "#ff7f0e", "-."),
    "train_long": ("Train with longer loops", "#9467bd", ":"),
    "norm_clip": ("Norm clipping", "#8c564b", ":"),
    "step_decay": ("Step decay u*min(1,T0/t)", "#2ca02c", "--"),
    "lenz_radial": ("Lenz (radial only)", "#1f77b4", "-"),
    "lenz_full": ("Lenz (full: radial + AC)", "#17becf", "-"),
}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def band(ax, r, key, mode):
    m, s = np.array(r[key + "_mean"]), np.array(r[key + "_std"])
    x = np.arange(1, len(m) + 1)
    lab, c, ls = STY[mode]
    ax.plot(x, m, color=c, ls=ls, lw=2.2 if mode.startswith("lenz") else 1.8, label=lab)
    ax.fill_between(x, m - s, m + s, color=c, alpha=0.12)


# v2: graph task
v2 = json.load(open(os.path.join(HERE, "results_rigorous.json")))["results"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
for mode in v2:
    band(axes[0], v2[mode], "clean_acc", mode)
    band(axes[1], v2[mode], "rank", mode)
axes[0].set(title="(a) v2 graph task: accuracy vs. loop count", xlabel="Test-time loops T", ylabel="Node sink accuracy", ylim=(0, 1.03))
axes[1].set(title="(b) v2 graph task: effective rank", xlabel="Loop t", ylabel="Effective rank")
for ax in axes:
    ax.axvline(6, color="gray", ls=":")
axes[0].legend(fontsize=8, loc="lower left")
fig.savefig(os.path.join(HERE, "fig_v2_graph.png"), dpi=200)
plt.close(fig)

# v3: prefix-XOR
v3 = json.load(open(os.path.join(HERE, "results_v3.json")))["results"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
for i, n in enumerate((12, 24, 32)):
    for mode in v3:
        band(axes[i], v3[mode], f"seq_acc_n{n}", mode)
    axes[i].axvline(n, color="gray", ls=":")
    axes[i].set(title=f"v3 prefix-XOR, length n={n}" + (" (train length)" if n == 12 else " (extrapolation)"),
                xlabel="Test-time loops T", ylabel="Whole-sequence accuracy", ylim=(0, 1.03))
axes[0].legend(fontsize=8, loc="lower right")
fig.savefig(os.path.join(HERE, "fig_v3_prefix_xor.png"), dpi=200)
plt.close(fig)
print("ok")
