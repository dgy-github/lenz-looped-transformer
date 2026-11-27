"""Plot Automatic Capture + 137.5 deg Torque vs. Halt results on v2 and v3."""
import json
import os
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results_capture_torque.json"), encoding="utf-8"))

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)

STY = {
    "baseline": ("Baseline (untreated)", "#d62728", "--", 1.8),
    "capture_drift_torque": ("Capture (drift) + 137.5° Torque", "#ff7f0e", "-.", 2.0),
    "capture_both_torque": ("Capture (drift+sharp) + 137.5° Torque", "#9467bd", ":", 2.0),
    "capture_both_halt": ("Capture (drift+sharp) + Halt (v=0)", "#1f77b4", "-", 2.5),
}

# Panel A: v2 clean
ax = axes[0]
x2 = np.arange(1, 65)
for m, (lab, col, ls, lw) in STY.items():
    r = d["v2"]["results"][f"{m}_clean"]
    mean, std = np.array(r["acc_mean"]), np.array(r["acc_std"])
    ax.plot(x2, mean, label=lab, color=col, ls=ls, lw=lw)
    ax.fill_between(x2, mean - std, mean + std, color=col, alpha=0.13)
ax.axvline(6, color="gray", ls=":", lw=1.2)
ax.set(title="(a) v2 graph task (clean, inference-only)", xlabel="Test-time loops T", ylabel="Node sink accuracy", ylim=(0.6, 1.03))
ax.legend(fontsize=8, loc="lower left")

# Panel B: v3 n=12
ax = axes[1]
x3 = np.arange(1, 97)
for m, (lab, col, ls, lw) in STY.items():
    r = d["v3"]["results"][m]
    mean, std = np.array(r["seq_acc_n12_mean"]), np.array(r["seq_acc_n12_std"])
    ax.plot(x3, mean, label=lab, color=col, ls=ls, lw=lw)
    ax.fill_between(x3, mean - std, mean + std, color=col, alpha=0.13)
ax.axvline(12, color="gray", ls=":", lw=1.2)
ax.set(title="(b) v3 prefix-XOR n=12 (train length)", xlabel="Test-time loops T", ylabel="Whole-sequence accuracy", ylim=(-0.02, 1.03))

# Panel C: v3 n=24 extrapolation
ax = axes[2]
for m, (lab, col, ls, lw) in STY.items():
    r = d["v3"]["results"][m]
    mean, std = np.array(r["seq_acc_n24_mean"]), np.array(r["seq_acc_n24_std"])
    ax.plot(x3, mean, label=lab, color=col, ls=ls, lw=lw)
    ax.fill_between(x3, mean - std, mean + std, color=col, alpha=0.13)
ax.axvline(24, color="gray", ls=":", lw=1.2)
ax.set(title="(c) v3 prefix-XOR n=24 (2x extrapolation)", xlabel="Test-time loops T", ylabel="Whole-sequence accuracy", ylim=(-0.02, 1.03))
ax.legend(fontsize=8, loc="upper right")

fig.savefig(os.path.join(HERE, "fig_capture_torque.png"), dpi=200)
plt.close(fig)
print("Saved fig_capture_torque.png")
