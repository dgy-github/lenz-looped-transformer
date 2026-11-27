"""Summarize and plot inference-only torque test results (THEORY.md Section 11)."""
import json
import os
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results_torque.json"), encoding="utf-8"))

print("=== Noisy (sigma=1.5) Summary ===")
for k, v in d.items():
    if "noisy" in k:
        print(
            f"{k:44s} @6={v['acc_mean'][5]:.3f} @32={v['acc_mean'][31]:.3f} "
            f"@64={v['acc_mean'][63]:.3f}+-{v['acc_std'][63]:.3f} norm64={v['norm_mean'][63]:.1f}"
        )

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
x = np.arange(1, 65)


def plot_curve(ax, key, label, color, ls="-", lw=2.0):
    m = np.array(d[key]["acc_mean"])
    s = np.array(d[key]["acc_std"])
    ax.plot(x, m, label=label, color=color, ls=ls, lw=lw)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.14)


# Panel A: Clean accuracy (from_t0 vs after_t6 at 137.5 deg)
ax = axes[0]
plot_curve(ax, "baseline_clean", "Baseline (0 deg)", "#d62728", "--")
plot_curve(ax, "from_t0|all_dims|137.5|clean", "from_t0: all_dims (137.5 deg)", "#9467bd", ":")
plot_curve(ax, "from_t0|null_only|137.5|clean", "from_t0: null_only (137.5 deg)", "#ff7f0e", "-.")
plot_curve(ax, "after_t6|null_only|137.5|clean", "after_t6: null_only (137.5 deg)", "#2ca02c", "-.")
plot_curve(ax, "after_t6|all_dims|137.5|clean", "after_t6: all_dims (137.5 deg)", "#1f77b4", "-", 2.5)
ax.axvline(6, color="gray", ls=":", lw=1.2)
ax.set(title="(a) Clean accuracy: onset & subspace", xlabel="Test-time loops T", ylabel="Node sink accuracy", ylim=(-0.02, 1.05))
ax.legend(fontsize=8, loc="center right")

# Panel B: Norm containment (clean)
ax = axes[1]
for key, lab, col, ls in [
    ("baseline_clean", "Baseline (0 deg)", "#d62728", "--"),
    ("after_t6|null_only|137.5|clean", "after_t6: null_only", "#2ca02c", "-."),
    ("after_t6|all_dims|137.5|clean", "after_t6: all_dims (137.5 deg)", "#1f77b4", "-"),
    ("from_t0|all_dims|137.5|clean", "from_t0: all_dims (137.5 deg)", "#9467bd", ":"),
]:
    m = np.array(d[key]["norm_mean"])
    s = np.array(d[key]["norm_std"])
    ax.plot(x, m, label=lab, color=col, ls=ls, lw=2.0)
    ax.fill_between(x, m - s, m + s, color=col, alpha=0.14)
ax.axvline(6, color="gray", ls=":", lw=1.2)
ax.set(title="(b) Hidden-state norm ||h^(t)||_2", xlabel="Loop t", ylabel="Mean L2 norm")
ax.legend(fontsize=8, loc="upper left")

# Panel C: Angle sweep under noise (after_t6 | all_dims | noisy)
ax = axes[2]
plot_curve(ax, "baseline_noisy", "Baseline (0 deg)", "#d62728", "--")
for ang, col, ls in [("90", "#ff7f0e", "-."), ("120", "#2ca02c", ":"), ("137.5", "#1f77b4", "-"), ("144", "#9467bd", "--")]:
    plot_curve(ax, f"after_t6|all_dims|{ang}|noisy", f"after_t6 all_dims ({ang} deg)", col, ls, 2.2 if ang == "137.5" else 1.7)
ax.axvline(6, color="gray", ls=":", lw=1.2)
ax.set(title=r"(c) Angle sweep under noise ($\sigma=1.5$)", xlabel="Test-time loops T", ylabel="Perturbed accuracy", ylim=(0.35, 0.85))
ax.legend(fontsize=8, loc="lower left")

fig.savefig(os.path.join(HERE, "fig_torque.png"), dpi=200)
plt.close(fig)
print("Saved fig_torque.png")
