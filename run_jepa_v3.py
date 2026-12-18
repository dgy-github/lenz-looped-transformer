"""
Pre-registered Tier-2 experiment (PREREG_jepa.md):
Training-time JEPA latent fixed-point / predictor consistency objectives on v3 (Prefix-XOR),
compared against baseline, ce_extra_k (fair unroll-depth ablation), and lenz_radial (R=160.0).

Usage:
  python run_jepa_v3.py --smoke
  python run_jepa_v3.py
  python run_jepa_v3.py --train-one --mode jepa_fp --hp 0.5 --seed 42 --ckpt v3_ckpts/jepa_fp_0.5_seed42.pt
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diag_v3_oracle_halt import K_REQ, TAU_COS, TAU_P, mean_std
from run_capture_torque import TEST_SEEDS, run_capture_loop
from run_v3 import (
    BATCH,
    D,
    MAX_LOOPS,
    N_TRAIN,
    STEPS,
    T_TRAIN,
    Model as V3Model,
    make_batch,
    radial_containment,
    score as score_v3,
    set_seed,
)

HERE = os.path.dirname(os.path.abspath(__file__))
K_EXTRA = 4
LAM_GRID = [0.5, 2.0]
LENZ_HP = 160.0


def train_mode(mode: str, hp, seed: int, steps: int = STEPS) -> V3Model:
    set_seed(seed)
    v3_arch_mode = "lenz_radial" if mode == "lenz_radial" else "baseline"
    model = V3Model(v3_arch_mode, hp if mode == "lenz_radial" else None)

    params = list(model.parameters())
    pred_mlp = None
    if mode == "jepa_pred":
        pred_mlp = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        params += list(pred_mlp.parameters())

    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    lo, hi = T_TRAIN
    for _ in range(steps):
        xb, yb = make_batch(BATCH, N_TRAIN)
        T = int(np.random.randint(lo, hi + 1))

        if mode in ("baseline", "lenz_radial"):
            loss = F.cross_entropy(model(xb, T).reshape(-1, 2), yb.reshape(-1))
        else:
            x = model.pre(model.emb(xb))
            h = x
            for _t in range(T):
                h = h + model.core(h, x)

            z_T = model.cn(h)
            ce_main = F.cross_entropy(model.head(z_T).reshape(-1, 2), yb.reshape(-1))
            z_target = z_T.detach()

            extra_loss = 0.0
            for _k in range(K_EXTRA):
                h = h + model.core(h, x)
                z_k = model.cn(h)
                if mode == "ce_extra_k":
                    extra_loss = extra_loss + F.cross_entropy(model.head(z_k).reshape(-1, 2), yb.reshape(-1))
                elif mode == "jepa_fp":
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
        sch.step()

    model.eval()
    return model


def _step_update_fn(model: V3Model):
    if model.mode == "lenz_radial":
        return lambda h, x: radial_containment(model.core(h, x), h, x, model.hp)
    return model.core


@torch.no_grad()
def eval_model_both(
    model: V3Model,
    split: str,
    lengths=(12, 24, 32),
    max_loops: int = MAX_LOOPS,
    batch_eval: int = 512,
):
    model.eval()
    set_seed(1001 if split == "val" else 2026)
    step_fn = _step_update_fn(model)
    readout_fn = lambda h: model.head(model.cn(h))

    raw_res, cap_res = {}, {}
    for n in lengths:
        xb, yb = make_batch(batch_eval, n)
        x = model.pre(model.emb(xb))

        # Raw inference
        h = x
        seq_acc, bit_acc, norms = [], [], []
        ever_seq = torch.zeros(xb.shape[0], dtype=torch.bool, device=x.device)
        for _ in range(max_loops):
            h = h + step_fn(h, x)
            pred = readout_fn(h).argmax(dim=-1)
            eq = pred == yb
            seq_ok = eq.all(dim=-1)
            ever_seq |= seq_ok
            seq_acc.append(seq_ok.float().mean().item())
            bit_acc.append(eq.float().mean().item())
            norms.append(h.norm(dim=-1).mean().item())

        raw_res[f"seq_acc_n{n}"] = seq_acc
        raw_res[f"bit_acc_n{n}"] = bit_acc
        raw_res[f"norm_n{n}"] = norms
        raw_res[f"ever_seq_acc_n{n}"] = float(ever_seq.float().mean().item())
        raw_res[f"peak_seq_acc_n{n}"] = float(max(seq_acc))

        # Inference + Capture & Halt
        logits, c_norms, c_fracs = run_capture_loop(
            step_fn, readout_fn, x, max_loops, "capture_both_halt", TAU_COS, TAU_P, K_REQ, 0.0
        )
        cap_res[f"seq_acc_n{n}"] = [(lg.argmax(-1) == yb).all(-1).float().mean().item() for lg in logits]
        cap_res[f"norm_n{n}"] = c_norms
        cap_res[f"cap_n{n}"] = c_fracs

    if tuple(lengths) == (12, 24, 32):
        raw_res["score"] = score_v3(raw_res)
        cap_res["score"] = score_v3(cap_res)
    else:
        raw_res["score"] = float(np.mean([np.mean(raw_res[f"seq_acc_n{n}"][n - 1 :]) for n in lengths]))
        cap_res["score"] = float(np.mean([np.mean(cap_res[f"seq_acc_n{n}"][n - 1 :]) for n in lengths]))
    return raw_res, cap_res


def ckpt_name(mode: str, hp, seed: int) -> str:
    if mode == "baseline":
        return f"baseline_seed{seed}.pt"
    hp_tag = "none" if hp is None else str(hp)
    return f"{mode}_hp{hp_tag}_seed{seed}.pt"


def load_ckpt(mode: str, hp, path: str) -> V3Model:
    arch_mode = "lenz_radial" if mode == "lenz_radial" else "baseline"
    m = V3Model(arch_mode, hp if mode == "lenz_radial" else None)
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    return m


def ensure_checkpoints(jobs):
    """jobs: list of (mode, hp, seed). Trains missing checkpoints in parallel."""
    ckpt_dir = os.path.join(HERE, "v3_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    script_path = os.path.abspath(__file__)

    def _ensure(job):
        mode, hp, seed = job
        path = os.path.join(ckpt_dir, ckpt_name(mode, hp, seed))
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


def run_smoke():
    t0 = time.time()
    torch.set_num_threads(4)
    print("[smoke] Running 5-step smoke test across all 5 modes...", flush=True)
    smoke_jobs = [
        ("baseline", None),
        ("ce_extra_k", None),
        ("lenz_radial", LENZ_HP),
        ("jepa_fp", 0.5),
        ("jepa_pred", 0.5),
    ]
    for mode, hp in smoke_jobs:
        ts = time.time()
        m = train_mode(mode, hp, seed=0, steps=5)
        raw_r, cap_r = eval_model_both(m, "val", lengths=(8, 12, 16), max_loops=20, batch_eval=32)
        print(
            f"[smoke] {mode:12s} raw_score={raw_r['score']:.3f} cap_score={cap_r['score']:.3f} "
            f"({time.time() - ts:.2f}s)",
            flush=True,
        )
    print(f"[smoke] All 5 modes passed in {time.time() - t0:.2f}s.", flush=True)


def run_full():
    t0 = time.time()
    print("=== PREREG_jepa.md: Training-Time JEPA Experiment on v3 ===", flush=True)

    # 1. Validation tuning on seed=0 for jepa_fp and jepa_pred
    val_jobs = [("jepa_fp", lam, 0) for lam in LAM_GRID] + [("jepa_pred", lam, 0) for lam in LAM_GRID]
    val_ckpts = ensure_checkpoints(val_jobs)

    torch.set_num_threads(4)
    best_lam = {}
    val_scores = {}
    for mode in ("jepa_fp", "jepa_pred"):
        val_scores[mode] = {}
        for lam in LAM_GRID:
            m = load_ckpt(mode, lam, val_ckpts[(mode, lam, 0)])
            raw_r, cap_r = eval_model_both(m, "val")
            val_scores[mode][str(lam)] = {"raw": raw_r["score"], "cap_halt": cap_r["score"]}
        best_lam[mode] = max(LAM_GRID, key=lambda l: val_scores[mode][str(l)]["raw"])
        print(f"[val tune] {mode:10s} scores={val_scores[mode]} -> best lam={best_lam[mode]}", flush=True)

    # 2. Train missing test checkpoints across seeds [42, 123, 777]
    methods = [
        ("baseline", None),
        ("ce_extra_k", None),
        ("lenz_radial", LENZ_HP),
        ("jepa_fp", best_lam["jepa_fp"]),
        ("jepa_pred", best_lam["jepa_pred"]),
    ]
    test_jobs = [(mode, hp, s) for mode, hp in methods for s in TEST_SEEDS]
    test_ckpts = ensure_checkpoints(test_jobs)

    # 3. Evaluate all test models (raw + Capture & Halt)
    torch.set_num_threads(4)
    per_seed = {mode: {} for mode, _ in methods}
    for mode, hp in methods:
        for s in TEST_SEEDS:
            ts = time.time()
            m = load_ckpt(mode, hp, test_ckpts[(mode, hp, s)])
            raw_r, cap_r = eval_model_both(m, "test")
            per_seed[mode][str(s)] = {"raw": raw_r, "cap_halt": cap_r}
            print(
                f"[test] {mode:11s} seed={s:3d} raw={raw_r['score']:.3f} cap_halt={cap_r['score']:.3f} "
                f"ever24={raw_r['ever_seq_acc_n24']:.3f} ever32={raw_r['ever_seq_acc_n32']:.3f} ({time.time() - ts:.1f}s)",
                flush=True,
            )

    summary = {}
    for regime in ("raw", "cap_halt"):
        summary[regime] = {}
        print(f"\n=== Summary ({regime}) across test seeds {TEST_SEEDS} ===", flush=True)
        print(
            f"{'Method':12s} | {'Score':15s} | {'n12@96':13s} | {'n24@96':13s} | {'n32@96':13s} | {'norm24@96':11s}",
            flush=True,
        )
        print("-" * 92, flush=True)
        for mode, _ in methods:
            sc_m, sc_s = mean_std([per_seed[mode][str(s)][regime]["score"] for s in TEST_SEEDS])
            n12_m, n12_s = mean_std([per_seed[mode][str(s)][regime]["seq_acc_n12"][95] for s in TEST_SEEDS])
            n24_m, n24_s = mean_std([per_seed[mode][str(s)][regime]["seq_acc_n24"][95] for s in TEST_SEEDS])
            n32_m, n32_s = mean_std([per_seed[mode][str(s)][regime]["seq_acc_n32"][95] for s in TEST_SEEDS])
            nm_m, nm_s = mean_std([per_seed[mode][str(s)][regime]["norm_n24"][95] for s in TEST_SEEDS])
            entry = {
                "score_mean": sc_m,
                "score_std": sc_s,
                "score_per_seed": [per_seed[mode][str(s)][regime]["score"] for s in TEST_SEEDS],
                "n12_at_96_mean": n12_m,
                "n12_at_96_std": n12_s,
                "n24_at_96_mean": n24_m,
                "n24_at_96_std": n24_s,
                "n32_at_96_mean": n32_m,
                "n32_at_96_std": n32_s,
                "norm_n24_at_96_mean": nm_m,
                "norm_n24_at_96_std": nm_s,
            }
            if regime == "raw":
                for n in (12, 24, 32):
                    em, es = mean_std([per_seed[mode][str(s)]["raw"][f"ever_seq_acc_n{n}"] for s in TEST_SEEDS])
                    pm, ps = mean_std([per_seed[mode][str(s)]["raw"][f"peak_seq_acc_n{n}"] for s in TEST_SEEDS])
                    entry[f"ever_seq_acc_n{n}_mean"] = em
                    entry[f"ever_seq_acc_n{n}_std"] = es
                    entry[f"peak_seq_acc_n{n}_mean"] = pm
                    entry[f"peak_seq_acc_n{n}_std"] = ps
            summary[regime][mode] = entry
            print(
                f"{mode:12s} | {sc_m:.3f} +- {sc_s:.3f} | {n12_m:.3f} +- {n12_s:.3f} | "
                f"{n24_m:.3f} +- {n24_s:.3f} | {n32_m:.3f} +- {n32_s:.3f} | {nm_m:5.1f} +- {nm_s:4.1f}",
                flush=True,
            )

    print("\n--- Raw Backbone OOD Ceiling (ever_seq_acc & peak_seq_acc) ---", flush=True)
    for mode, _ in methods:
        e = summary["raw"][mode]
        print(
            f"{mode:12s} | ever n12={e['ever_seq_acc_n12_mean']:.3f} n24={e['ever_seq_acc_n24_mean']:.3f} "
            f"n32={e['ever_seq_acc_n32_mean']:.3f} | peak n24={e['peak_seq_acc_n24_mean']:.3f} n32={e['peak_seq_acc_n32_mean']:.3f}",
            flush=True,
        )

    out_path = os.path.join(HERE, "results_jepa_v3.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": TEST_SEEDS,
                "k_extra": K_EXTRA,
                "best_lam": best_lam,
                "val_scores": val_scores,
                "summary": summary,
                "per_seed": per_seed,
            },
            f,
            indent=2,
        )
    print(f"\nAll done in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--train-one", action="store_true")
    p.add_argument("--mode", type=str)
    p.add_argument("--hp", type=str, default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", type=str)
    p.add_argument("--steps", type=int, default=STEPS)
    args = p.parse_args()

    if args.smoke:
        run_smoke()
        return

    if args.train_one:
        torch.set_num_threads(3)
        hp = None if args.hp == "none" else float(args.hp)
        ts = time.time()
        m = train_mode(args.mode, hp, args.seed, steps=args.steps)
        torch.save(m.state_dict(), args.ckpt)
        print(f"[train] {args.mode} hp={hp} seed={args.seed} saved in {time.time() - ts:.0f}s", flush=True)
        return

    run_full()


if __name__ == "__main__":
    main()
