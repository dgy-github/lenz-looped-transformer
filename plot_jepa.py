"""Plot v2 and v3 JEPA latent fixed-point + Lenz complementarity results."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ("42", "123", "777")

v2 = json.load(open(os.path.join(HERE, "results_jepa_v2.json"), encoding="utf-8"))
v3 = json.load(open(os.path.join(HERE, "results_jepa_v3.json"), encoding="utf-8"))
combo = json.load(open(os.path.join(HERE, "results_jepa_combo.json"), encoding="utf-8"))


def curve_stats(per_seed_dict, mode, *keys):
    arr = []
    for s in SEEDS:
        cur = per_seed_dict[mode][s]
        for k in keys:
            cur = cur[k]
        arr.append(cur)
    a = np.asarray(arr, dtype=np.float64)
    return a.mean(axis=0), a.std(axis=0)


def plot_band(ax, x, mean, std, label, color, ls="-", lw=2.0):
    ax.plot(x, mean, label=label, color=color, ls=ls, lw=lw)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12)


plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), constrained_layout=True)

# Panel (a): v2 clean (raw)
ax = axes[0, 0]
x2 = np.arange(1, 65)
v2_clean_specs = [
    (v2["per_seed"], "baseline", "Baseline (raw)", "#7f7f7f", "--", 1.8),
    (v2["per_seed"], "lenz_radial", "Lenz radial (R=30)", "#2ca02c", "-.", 2.0),
    (v2["per_seed"], "jepa_fp", "JEPA-FP (no noise)", "#d62728", ":", 2.0),
    (v2["per_seed"], "jepa_fp_noisy", "JEPA-FP + noise", "#ff7f0e", "-", 2.0),
    (combo["v2"]["per_seed"], "lenz_jepa_fp_noisy", "Lenz + JEPA-FP + noise", "#1f77b4", "-", 2.5),
]
for src, mode, lab, col, ls, lw in v2_clean_specs:
    m, s = curve_stats(src, mode, "raw", "clean_acc")
    plot_band(ax, x2, m, s, lab, col, ls, lw)
ax.axvline(6, color="gray", ls=":", lw=1.1)
ax.set(
    title="(a) v2 graph task (clean, raw inference)",
    xlabel="Test-time loops T",
    ylabel="Node sink accuracy",
    ylim=(0.35, 1.03),
)
ax.legend(fontsize=8, loc="lower left")

# Panel (b): v2 noisy (sigma=1.5, raw)
ax = axes[0, 1]
v2_noisy_specs = [
    (v2["per_seed"], "baseline", "Baseline (raw)", "#7f7f7f", "--", 1.8),
    (v2["per_seed"], "ce_extra_k", "CE @ T+4", "#9467bd", ":", 1.9),
    (v2["per_seed"], "lenz_radial", "Lenz radial (R=30)", "#2ca02c", "-.", 2.0),
    (v2["per_seed"], "jepa_fp_noisy", "JEPA-FP + noise", "#ff7f0e", "-", 2.0),
    (combo["v2"]["per_seed"], "lenz_jepa_fp_noisy", "Lenz + JEPA-FP + noise", "#1f77b4", "-", 2.5),
]
for src, mode, lab, col, ls, lw in v2_noisy_specs:
    m, s = curve_stats(src, mode, "raw", "noisy_acc")
    plot_band(ax, x2, m, s, lab, col, ls, lw)
ax.axvline(6, color="gray", ls=":", lw=1.1)
ax.set(
    title="(b) v2 graph task (step noise sigma=1.5, raw)",
    xlabel="Test-time loops T",
    ylabel="Node sink accuracy",
    ylim=(0.25, 1.03),
)
ax.legend(fontsize=8, loc="upper right")

# Panels (c) & (d): v3 prefix-XOR n=24 and n=32
x3 = np.arange(1, 97)
v3_specs = [
    (v3["per_seed"], "baseline", "raw", "Baseline (raw)", "#7f7f7f", "--", 1.6),
    (v3["per_seed"], "baseline", "cap_halt", "Baseline (+Halt)", "#8c564b", "--", 1.9),
    (v3["per_seed"], "ce_extra_k", "cap_halt", "CE @ T+4 (+Halt)", "#9467bd", ":", 1.9),
    (v3["per_seed"], "jepa_fp", "cap_halt", "JEPA-FP (+Halt)", "#2ca02c", "-.", 2.0),
    (combo["v3"]["per_seed"], "jepa_fp_noisy", "raw", "JEPA-FP + noise (raw)", "#ff7f0e", "-", 2.0),
    (combo["v3"]["per_seed"], "jepa_fp_noisy", "cap_halt", "JEPA-FP + noise (+Halt)", "#1f77b4", "-", 2.5),
]

for ax, n, title in (
    (axes[1, 0], 24, "(c) v3 prefix-XOR n=24 (2x extrapolation)"),
    (axes[1, 1], 32, "(d) v3 prefix-XOR n=32 (2.67x extrapolation)"),
):
    for src, mode, regime, lab, col, ls, lw in v3_specs:
        m, s = curve_stats(src, mode, regime, f"seq_acc_n{n}")
        plot_band(ax, x3, m, s, lab, col, ls, lw)
    ax.axvline(n, color="gray", ls=":", lw=1.1)
    ax.set(
        title=title,
        xlabel="Test-time loops T",
        ylabel="Whole-sequence accuracy",
        ylim=(-0.02, 1.03),
    )
    ax.legend(fontsize=8, loc="upper left")

out_path = os.path.join(HERE, "fig_jepa_dynamics.png")
fig.savefig(out_path, dpi=200)
plt.close(fig)
print(f"Saved {out_path}")
