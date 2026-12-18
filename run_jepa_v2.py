"""
Pre-registered cross-task experiment on v2 (4-sink graph) from PREREG_jepa_v2.md:
Compares baseline, ce_extra_k, lenz_radial (R=30.0), jepa_fp, jepa_fp_noisy,
and jepa_pred across clean@64, noisy@64 (sigma=1.5), and ood_deep@64,
both Raw and + Capture & Halt (tau_cos=0.95, tau_p=0.90, K=2).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diag_v3_oracle_halt import mean_std
from run_capture_torque import TEST_SEEDS, run_capture_loop
from run_experiment import generate_graph_batch, set_seed
from run_rigorous import (
    BATCH,
    MAX_LOOPS,
    N_NODES,
    NOISE_STD,
    TRAIN_STEPS,
    LoopModel,
    evaluate as eval_v2_raw,
    radial_containment,
    selection_score,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(tempfile.gettempdir(), "lenz_v2_jepa_ckpts")
K_EXTRA = 4
NOISE_TRAIN_STD = 0.5
LAM_GRID = [0.5, 2.0]
LENZ_HP = 30.0
CAP_HP = (0.95, 0.90, 2)


def train_v2_mode(mode: str, hp, seed: int, steps: int = TRAIN_STEPS) -> LoopModel:
    set_seed(seed)
    arch_mode = "lenz_radial" if mode == "lenz_radial" else "baseline"
    model = LoopModel(arch_mode, hp if mode == "lenz_radial" else None)

    params = list(model.parameters())
    pred_mlp = None
    if mode == "jepa_pred":
        d = model.head.in_features
        pred_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        params += list(pred_mlp.parameters())

    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    model.train()
    for _ in range(steps):
        nxt, snk, _ = generate_graph_batch(BATCH, N_NODES, 1, 5)
        T = int(np.random.randint(4, 7))

        if mode in ("baseline", "lenz_radial"):
            loss = F.cross_entropy(model(nxt, T).reshape(-1, N_NODES), snk.reshape(-1))
        else:
            B, N = nxt.shape
            pos = torch.arange(N).unsqueeze(0).expand(B, N)
            x = model.prelude(torch.cat([model.pos_emb(pos), model.ptr_emb(nxt)], dim=-1))
            h = x
            for _t in range(T):
                h = h + model.core(h, x)

            z_T = model.coda_norm(h)
            ce_main = F.cross_entropy(model.head(z_T).reshape(-1, N_NODES), snk.reshape(-1))
            z_target = z_T.detach()

            extra_loss = 0.0
            for _k in range(K_EXTRA):
                u = model.core(h, x)
                if mode == "jepa_fp_noisy":
                    u = u + torch.randn_like(u) * NOISE_TRAIN_STD
                h = h + u
                z_k = model.coda_norm(h)
                if mode == "ce_extra_k":
                    extra_loss = extra_loss + F.cross_entropy(model.head(z_k).reshape(-1, N_NODES), snk.reshape(-1))
                elif mode in ("jepa_fp", "jepa_fp_noisy"):
                    extra_loss = extra_loss + float(hp) * F.mse_loss(z_k, z_target)
                elif mode == "jepa_pred":
                    extra_loss = extra_loss + float(hp) * F.mse_loss(pred_mlp(z_k), z_target)
                else:
                    raise ValueError(f"Unknown mode: {mode}")

            loss = ce_main + extra_loss / K_EXTRA

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def eval_v2_capture_halt(model: LoopModel, clean):
    model.eval()
    nxt, snk, _ = clean
    B, N = nxt.shape
    pos = torch.arange(N).unsqueeze(0).expand(B, N)
    x = model.prelude(torch.cat([model.pos_emb(pos), model.ptr_emb(nxt)], dim=-1))
    step_fn = (lambda h, x_: radial_containment(model.core(h, x_), h, x_, model.hp)) if model.mode == "lenz_radial" else model.core
    tau_cos, tau_p, k_req = CAP_HP

    out = {}
    for nlabel, nstd in (("clean", 0.0), ("noisy", NOISE_STD)):
        logits, norms, cap_fracs = run_capture_loop(
            step_fn, model.readout, x, MAX_LOOPS, "capture_both_halt", tau_cos, tau_p, k_req, nstd
        )
        out[f"{nlabel}_acc"] = [(lg.argmax(-1) == snk).float().mean().item() for lg in logits]
        out[f"{nlabel}_norm"] = norms
        out[f"{nlabel}_cap_frac"] = cap_fracs
    return out


def ckpt_path(mode: str, hp, seed: int) -> str:
    hp_tag = "none" if hp is None else str(hp)
    return os.path.join(CKPT_DIR, f"{mode}_hp{hp_tag}_seed{seed}.pt")


def load_ckpt(mode: str, hp, path: str) -> LoopModel:
    arch_mode = "lenz_radial" if mode == "lenz_radial" else "baseline"
    m = LoopModel(arch_mode, hp if mode == "lenz_radial" else None)
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    return m


def ensure_checkpoints(jobs):
    os.makedirs(CKPT_DIR, exist_ok=True)
    script_path = os.path.abspath(__file__)

    def _ensure(job):
        mode, hp, seed = job
        path = ckpt_path(mode, hp, seed)
        if not os.path.exists(path):
            hp_str = "none" if hp is None else str(hp)
            subprocess.run(
                [sys.executable, script_path, "--train-one", "--mode", mode, "--hp", hp_str, "--seed", str(seed), "--ckpt", path],
                check=True,
                cwd=HERE,
            )
        return (mode, hp, seed), path

    with ThreadPoolExecutor(max_workers=4) as ex:
        return dict(ex.map(_ensure, jobs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-one", action="store_true")
    p.add_argument("--mode", type=str)
    p.add_argument("--hp", type=str, default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", type=str)
    args = p.parse_args()

    if args.train_one:
        torch.set_num_threads(3)
        hp = None if args.hp == "none" else float(args.hp)
        ts = time.time()
        m = train_v2_mode(args.mode, hp, args.seed)
        torch.save(m.state_dict(), args.ckpt)
        print(f"[train] {args.mode} hp={hp} seed={args.seed} saved in {time.time() - ts:.1f}s", flush=True)
        return

    t0 = time.time()
    print("=== PREREG_jepa_v2.md: Training-Time JEPA Experiment on v2 (Graph) ===", flush=True)

    set_seed(1001)
    val_clean = generate_graph_batch(512, N_NODES, 1, 5)
    val_ood = generate_graph_batch(512, N_NODES, 7, 10)
    set_seed(2026)
    test_clean = generate_graph_batch(512, N_NODES, 1, 5)
    test_ood = generate_graph_batch(512, N_NODES, 7, 10)

    # 1. Validation tuning on seed=0
    val_modes = ("jepa_fp", "jepa_fp_noisy", "jepa_pred")
    val_jobs = [(m, lam, 0) for m in val_modes for lam in LAM_GRID]
    val_ckpts = ensure_checkpoints(val_jobs)

    torch.set_num_threads(4)
    best_lam, val_scores = {}, {}
    for mode in val_modes:
        val_scores[mode] = {}
        for lam in LAM_GRID:
            m = load_ckpt(mode, lam, val_ckpts[(mode, lam, 0)])
            r = eval_v2_raw(m, val_clean, val_ood)
            val_scores[mode][str(lam)] = {
                "sel_score": selection_score(r),
                "clean@64": r["clean_acc"][63],
                "noisy@64": r["noisy_acc"][63],
            }
        best_lam[mode] = max(LAM_GRID, key=lambda l: val_scores[mode][str(l)]["sel_score"])
        print(f"[val tune] {mode:14s} {val_scores[mode]} -> best lam={best_lam[mode]}", flush=True)

    # 2. Train test models across seeds [42, 123, 777]
    methods = [
        ("baseline", None),
        ("ce_extra_k", None),
        ("lenz_radial", LENZ_HP),
        ("jepa_fp", best_lam["jepa_fp"]),
        ("jepa_fp_noisy", best_lam["jepa_fp_noisy"]),
        ("jepa_pred", best_lam["jepa_pred"]),
    ]
    test_jobs = [(m, hp, s) for m, hp in methods for s in TEST_SEEDS]
    test_ckpts = ensure_checkpoints(test_jobs)

    # 3. Evaluate Raw and + Capture & Halt
    torch.set_num_threads(4)
    per_seed = {m: {} for m, _ in methods}
    for mode, hp in methods:
        for s in TEST_SEEDS:
            m = load_ckpt(mode, hp, test_ckpts[(mode, hp, s)])
            raw_r = eval_v2_raw(m, test_clean, test_ood)
            cap_r = eval_v2_capture_halt(m, test_clean)
            per_seed[mode][str(s)] = {"raw": raw_r, "cap_halt": cap_r}

    summary = {"raw": {}, "cap_halt": {}}
    print("\n=== v2 Raw Summary (seeds 42, 123, 777; T=64) ===", flush=True)
    print(
        f"{'Method':14s} | {'clean@6':9s} | {'clean@64':13s} | {'noisy@64':13s} | {'ood@64':13s} | {'norm@64':11s} | {'rank@64':9s}",
        flush=True,
    )
    print("-" * 100, flush=True)
    for mode, _ in methods:
        c6_m, _ = mean_std([per_seed[mode][str(s)]["raw"]["clean_acc"][5] for s in TEST_SEEDS])
        c64_m, c64_s = mean_std([per_seed[mode][str(s)]["raw"]["clean_acc"][63] for s in TEST_SEEDS])
        n64_m, n64_s = mean_std([per_seed[mode][str(s)]["raw"]["noisy_acc"][63] for s in TEST_SEEDS])
        o64_m, o64_s = mean_std([per_seed[mode][str(s)]["raw"]["ood_deep_acc"][63] for s in TEST_SEEDS])
        nm_m, nm_s = mean_std([per_seed[mode][str(s)]["raw"]["norm"][63] for s in TEST_SEEDS])
        rk_m, _ = mean_std([per_seed[mode][str(s)]["raw"]["rank"][63] for s in TEST_SEEDS])
        summary["raw"][mode] = {
            "clean_at_6_mean": c6_m,
            "clean_at_64_mean": c64_m,
            "clean_at_64_std": c64_s,
            "clean_at_64_per_seed": [per_seed[mode][str(s)]["raw"]["clean_acc"][63] for s in TEST_SEEDS],
            "noisy_at_64_mean": n64_m,
            "noisy_at_64_std": n64_s,
            "noisy_at_64_per_seed": [per_seed[mode][str(s)]["raw"]["noisy_acc"][63] for s in TEST_SEEDS],
            "ood_at_64_mean": o64_m,
            "ood_at_64_std": o64_s,
            "norm_at_64_mean": nm_m,
            "norm_at_64_std": nm_s,
            "rank_at_64_mean": rk_m,
        }
        print(
            f"{mode:14s} | {c6_m:9.3f} | {c64_m:.3f} +- {c64_s:.3f} | {n64_m:.3f} +- {n64_s:.3f} | "
            f"{o64_m:.3f} +- {o64_s:.3f} | {nm_m:5.1f}+-{nm_s:4.1f} | {rk_m:9.2f}",
            flush=True,
        )

    print("\n=== v2 + Capture & Halt (tau_cos=0.95, tau_p=0.90, K=2; T=64) ===", flush=True)
    print(f"{'Method':14s} | {'clean@64':13s} | {'cap_clean@64':12s} | {'noisy@64':13s} | {'cap_noisy@64':12s}", flush=True)
    print("-" * 78, flush=True)
    for mode, _ in methods:
        c64_m, c64_s = mean_std([per_seed[mode][str(s)]["cap_halt"]["clean_acc"][63] for s in TEST_SEEDS])
        cc_m, _ = mean_std([per_seed[mode][str(s)]["cap_halt"]["clean_cap_frac"][63] for s in TEST_SEEDS])
        n64_m, n64_s = mean_std([per_seed[mode][str(s)]["cap_halt"]["noisy_acc"][63] for s in TEST_SEEDS])
        cn_m, _ = mean_std([per_seed[mode][str(s)]["cap_halt"]["noisy_cap_frac"][63] for s in TEST_SEEDS])
        summary["cap_halt"][mode] = {
            "clean_at_64_mean": c64_m,
            "clean_at_64_std": c64_s,
            "clean_cap_at_64_mean": cc_m,
            "noisy_at_64_mean": n64_m,
            "noisy_at_64_std": n64_s,
            "noisy_cap_at_64_mean": cn_m,
        }
        print(
            f"{mode:14s} | {c64_m:.3f} +- {c64_s:.3f} | {cc_m:12.3f} | {n64_m:.3f} +- {n64_s:.3f} | {cn_m:12.3f}",
            flush=True,
        )

    out_path = os.path.join(HERE, "results_jepa_v2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": TEST_SEEDS,
                "k_extra": K_EXTRA,
                "noise_train_std": NOISE_TRAIN_STD,
                "best_lam": best_lam,
                "val_scores": val_scores,
                "summary": summary,
                "per_seed": per_seed,
            },
            f,
            indent=2,
        )
    print(f"\nAll done in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
