"""
Tier-1 diagnostic: inference-only semantic subspace halting on cached v3 baseline
checkpoints (seeds 42, 123, 777), testing whether freezing only P(h) while
letting (I - P)h evolve avoids downstream communication breakage.
"""

import json
import os
import time

import torch

from diag_v3_oracle_halt import (
    K_REQ,
    TAU_COS,
    TAU_P,
    ensure_v3_checkpoints,
    load_v3_model,
    mean_std,
)
from run_capture_torque import TEST_SEEDS
from run_v3 import MAX_LOOPS as V3_MAX_LOOPS, Model as V3Model, make_batch as make_v3_batch, score as score_v3, set_seed

HERE = os.path.dirname(os.path.abspath(__file__))

MODES = [
    ("capture_both_halt", "full_halt", False),
    ("subspace_halt_2d", "subspace_2d", False),
    ("subspace_halt_2d_renorm", "subspace_2d_renorm", False),
    ("oracle_subspace_halt_2d", "subspace_2d", True),
    ("oracle_subspace_2d_renorm", "subspace_2d_renorm", True),
]


@torch.no_grad()
def run_subspace_mode(
    model: V3Model,
    proj_fn,
    x: torch.Tensor,
    yb: torch.Tensor,
    variant: str,
    require_oracle: bool,
):
    readout_fn = lambda h: model.head(model.cn(h))
    B, N, _ = x.shape
    pos_idx = torch.arange(N, device=x.device).unsqueeze(0).expand(B, N)

    h = x
    u_prev = None
    streak = torch.zeros(B, N, dtype=torch.long, device=x.device)
    captured = torch.zeros(B, N, dtype=torch.bool, device=x.device)
    r_perp = torch.zeros(B, N, 1, dtype=x.dtype, device=x.device)

    seq_acc, bit_acc, norms = [], [], []
    for t in range(V3_MAX_LOOPS):
        u = model.core(h, x)
        if u_prev is not None:
            cos_u = (u * u_prev).sum(dim=-1) / (u.norm(dim=-1) * u_prev.norm(dim=-1) + 1e-6)
            logits_cur = readout_fn(h)
            p_max = logits_cur.softmax(dim=-1).max(dim=-1).values
            cond = (cos_u > TAU_COS) & (p_max > TAU_P)
            streak = torch.where(cond, streak + 1, torch.zeros_like(streak))
            newly_captured = (~captured) & (streak >= K_REQ)
            if require_oracle:
                newly_captured = newly_captured & (t >= pos_idx) & (logits_cur.argmax(dim=-1) == yb)
            if variant == "subspace_2d_renorm" and newly_captured.any():
                cur_r = (h - proj_fn(h)).norm(dim=-1, keepdim=True)
                r_perp = torch.where(newly_captured.unsqueeze(-1), cur_r, r_perp)
            captured = captured | newly_captured
        u_prev = u

        h_uncap = h + u
        if variant == "full_halt":
            h_cap = h
        elif variant == "subspace_2d":
            h_cap = h + (u - proj_fn(u))
        elif variant == "subspace_2d_renorm":
            z = proj_fn(h)
            z_perp = (h - z) + (u - proj_fn(u))
            z_perp = z_perp * (r_perp / (z_perp.norm(dim=-1, keepdim=True) + 1e-6))
            h_cap = z + z_perp
        else:
            raise ValueError(variant)

        h = torch.where(captured.unsqueeze(-1), h_cap, h_uncap)
        pred = readout_fn(h).argmax(dim=-1)
        eq = pred == yb
        seq_acc.append(eq.all(dim=-1).float().mean().item())
        bit_acc.append(eq.float().mean().item())
        norms.append(h.norm(dim=-1).mean().item())

    return {
        "seq_acc": seq_acc,
        "bit_acc": bit_acc,
        "norm": norms,
        "cap_frac": float(captured.float().mean().item()),
    }


@torch.no_grad()
def evaluate_seed(model: V3Model):
    _, _, Vh = torch.linalg.svd(model.head.weight.detach(), full_matrices=False)
    V = Vh.T  # (D, 2) orthonormal basis of readout subspace
    proj_fn = lambda z: (z @ V) @ V.T

    set_seed(2026)
    res = {name: {} for name, _, _ in MODES}
    for n in (12, 24, 32):
        xb, yb = make_v3_batch(512, n)
        x = model.pre(model.emb(xb))
        for name, variant, req_oracle in MODES:
            out = run_subspace_mode(model, proj_fn, x, yb, variant, req_oracle)
            for k, v in out.items():
                res[name][f"{k}_n{n}"] = v
    for name, _, _ in MODES:
        res[name]["score"] = score_v3(res[name])
    return res


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    ckpts = ensure_v3_checkpoints(TEST_SEEDS)

    per_seed = {}
    for s in TEST_SEEDS:
        ts = time.time()
        m = load_v3_model(ckpts[s])
        per_seed[str(s)] = evaluate_seed(m)
        print(f"[eval] seed={s} done in {time.time() - ts:.1f}s", flush=True)

    summary = {}
    print("\n=== v3 Semantic Subspace Halt Diagnostic (seeds 42, 123, 777; T=96) ===", flush=True)
    print(f"{'Mode':26s} | {'Score':15s} | {'n12@96':13s} | {'n24@96':13s} | {'n32@96':13s} | {'norm_n24@96':11s}", flush=True)
    print("-" * 104, flush=True)
    for name, _, _ in MODES:
        sc_m, sc_s = mean_std([per_seed[str(s)][name]["score"] for s in TEST_SEEDS])
        n12_m, n12_s = mean_std([per_seed[str(s)][name]["seq_acc_n12"][95] for s in TEST_SEEDS])
        n24_m, n24_s = mean_std([per_seed[str(s)][name]["seq_acc_n24"][95] for s in TEST_SEEDS])
        n32_m, n32_s = mean_std([per_seed[str(s)][name]["seq_acc_n32"][95] for s in TEST_SEEDS])
        nm_m, nm_s = mean_std([per_seed[str(s)][name]["norm_n24"][95] for s in TEST_SEEDS])
        summary[name] = {
            "score_mean": sc_m,
            "score_std": sc_s,
            "score_per_seed": [per_seed[str(s)][name]["score"] for s in TEST_SEEDS],
            "n12_at_96_mean": n12_m,
            "n12_at_96_std": n12_s,
            "n24_at_96_mean": n24_m,
            "n24_at_96_std": n24_s,
            "n32_at_96_mean": n32_m,
            "n32_at_96_std": n32_s,
            "norm_n24_at_96_mean": nm_m,
            "norm_n24_at_96_std": nm_s,
        }
        print(
            f"{name:26s} | {sc_m:.3f} +- {sc_s:.3f} | {n12_m:.3f} +- {n12_s:.3f} | "
            f"{n24_m:.3f} +- {n24_s:.3f} | {n32_m:.3f} +- {n32_s:.3f} | {nm_m:5.1f} +- {nm_s:4.1f}",
            flush=True,
        )

    out_path = os.path.join(HERE, "results_v3_subspace_halt.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": TEST_SEEDS, "summary": summary, "per_seed": per_seed}, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
