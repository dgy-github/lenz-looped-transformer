"""
Inference-only Torque-as-Drift-Cure Test (THEORY.md Section 11).
Trains 3 untreated baseline models (seeds 42, 123, 777) on the v2 4-sink graph task,
then evaluates cumulative 2D-plane rotation R(k * theta) applied ONLY at inference time
across angles {0, 90, 120, 137.5, 144} deg, subspaces {all_dims, null_only, null_rot_dec_zero},
and onsets {from_t0, after_t6}.
"""

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from run_experiment import generate_graph_batch, set_seed
from run_rigorous import LoopModel, MAX_LOOPS, N_NODES, NOISE_STD, train

HERE = os.path.dirname(os.path.abspath(__file__))
ANGLES = [0.0, 90.0, 120.0, 137.507764, 144.0]  # exact golden angle = 360 * (1 - 1/phi)
SUBSPACES = ["all_dims", "null_only", "null_rot_dec_zero"]
ONSETS = ["from_t0", "after_t6"]
SEEDS = [42, 123, 777]


def get_readout_basis(model: LoopModel):
    """
    Compute exact orthonormal basis for the 16D readout rowspace and 48D nullspace
    from model.head.weight (shape: 16 x 64). Zero learned parameters.
    """
    W = model.head.weight.detach()  # (16, 64)
    _, _, Vh = torch.linalg.svd(W, full_matrices=True)  # Vh: (64, 64), rows are orthonormal
    rank = W.shape[0]  # 16
    Q_dec = Vh[:rank].T.contiguous()      # (64, 16)
    Q_null = Vh[rank:].T.contiguous()     # (64, 48)
    return Q_dec, Q_null


def rotate_pairs(z: torch.Tensor, angle_rad: float) -> torch.Tensor:
    """Apply 2D rotation by angle_rad to consecutive dimension pairs (0,1), (2,3), ..."""
    if angle_rad == 0.0:
        return z
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    z0 = z[..., 0::2]
    z1 = z[..., 1::2]
    out = torch.empty_like(z)
    out[..., 0::2] = c * z0 - s * z1
    out[..., 1::2] = s * z0 + c * z1
    return out


@torch.no_grad()
def eval_torque(
    model: LoopModel,
    Q_dec: torch.Tensor,
    Q_null: torch.Tensor,
    nxt: torch.Tensor,
    snk: torch.Tensor,
    angle_deg: float,
    subspace: str,
    onset: str,
    noise_std: float = 0.0,
):
    model.eval()
    B, N = nxt.shape
    pos = torch.arange(N).unsqueeze(0).expand(B, N)
    x = model.prelude(torch.cat([model.pos_emb(pos), model.ptr_emb(nxt)], dim=-1))
    h = x

    if noise_std > 0:
        torch.manual_seed(9999)

    onset_t = 0 if onset == "from_t0" else 6
    theta_rad = math.radians(angle_deg)

    accs, norms, vels, ranks = [], [], [], []
    k = 0  # cumulative torque step counter

    for t in range(MAX_LOOPS):
        u = model.core(h, x)
        if noise_std > 0:
            u = u + torch.randn_like(u) * noise_std

        if t >= onset_t and angle_deg != 0.0:
            k += 1
            ang = k * theta_rad
            if subspace == "all_dims":
                v = rotate_pairs(u, ang)
            elif subspace == "null_only":
                u_dec = (u @ Q_dec) @ Q_dec.T
                c_null = u @ Q_null
                u_null_rot = rotate_pairs(c_null, ang) @ Q_null.T
                v = u_dec + u_null_rot
            elif subspace == "null_rot_dec_zero":
                c_null = u @ Q_null
                v = rotate_pairs(c_null, ang) @ Q_null.T
            else:
                raise ValueError(subspace)
        else:
            v = u

        h = h + v
        logits = model.readout(h)
        accs.append((logits.argmax(-1) == snk).float().mean().item())
        norms.append(h.norm(dim=-1).mean().item())
        vels.append(v.norm(dim=-1).mean().item())
        Hs = h[:16] - h[:16].mean(1, keepdim=True)
        s_vals = torch.linalg.svdvals(Hs)
        p = s_vals / (s_vals.sum(-1, keepdim=True) + 1e-8)
        ranks.append(torch.exp(-(p * torch.log(p + 1e-8)).sum(-1)).mean().item())

    return {"acc": accs, "norm": norms, "vel": vels, "rank": ranks}


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.time()

    set_seed(2026)
    test_nxt, test_snk, _ = generate_graph_batch(512, N_NODES, 1, 5)

    # Train 3 untreated baseline models
    models = []
    for s in SEEDS:
        ts = time.time()
        m = train("baseline", None, s)
        Q_dec, Q_null = get_readout_basis(m)
        models.append((s, m, Q_dec, Q_null))
        print(f"[train] baseline seed={s} done in {time.time() - ts:.1f}s", flush=True)

    results = {}

    # Baseline (angle = 0)
    for noise_label, nstd in [("clean", 0.0), ("noisy", NOISE_STD)]:
        runs = [eval_torque(m, Qd, Qn, test_nxt, test_snk, 0.0, "all_dims", "from_t0", nstd) for _, m, Qd, Qn in models]
        agg = {}
        for k in ("acc", "norm", "vel", "rank"):
            arr = np.array([r[k] for r in runs])
            agg[k + "_mean"] = arr.mean(0).tolist()
            agg[k + "_std"] = arr.std(0).tolist()
        results[f"baseline_{noise_label}"] = agg
        print(
            f"[baseline | {noise_label:5s}] acc@6={agg['acc_mean'][5]:.3f} @32={agg['acc_mean'][31]:.3f} "
            f"@64={agg['acc_mean'][63]:.3f}+-{agg['acc_std'][63]:.3f} norm@64={agg['norm_mean'][63]:.1f} "
            f"rank@64={agg['rank_mean'][63]:.2f}",
            flush=True,
        )

    # Sweep all torque configurations
    for onset in ONSETS:
        for subspace in SUBSPACES:
            for ang in ANGLES:
                if ang == 0.0:
                    continue
                ang_tag = "137.5" if abs(ang - 137.5) < 0.1 else f"{int(ang)}"
                for noise_label, nstd in [("clean", 0.0), ("noisy", NOISE_STD)]:
                    runs = [
                        eval_torque(m, Qd, Qn, test_nxt, test_snk, ang, subspace, onset, nstd)
                        for _, m, Qd, Qn in models
                    ]
                    agg = {}
                    for k in ("acc", "norm", "vel", "rank"):
                        arr = np.array([r[k] for r in runs])
                        agg[k + "_mean"] = arr.mean(0).tolist()
                        agg[k + "_std"] = arr.std(0).tolist()
                    key = f"{onset}|{subspace}|{ang_tag}|{noise_label}"
                    results[key] = agg
                    if noise_label == "clean":
                        print(
                            f"[{onset:8s} | {subspace:17s} | {ang_tag:5s} deg | clean] "
                            f"acc@6={agg['acc_mean'][5]:.3f} @32={agg['acc_mean'][31]:.3f} "
                            f"@64={agg['acc_mean'][63]:.3f}+-{agg['acc_std'][63]:.3f} "
                            f"norm@64={agg['norm_mean'][63]:.1f} rank@64={agg['rank_mean'][63]:.2f}",
                            flush=True,
                        )

    out_path = os.path.join(HERE, "results_torque.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
