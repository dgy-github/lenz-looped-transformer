"""
Pre-registered follow-up (PREREG_jepa_combo.md):
1. v2: lenz_jepa_fp and lenz_jepa_fp_noisy (R=30.0, lam=0.5, sigma_train=0.5)
2. v3: jepa_fp_noisy and lenz_jepa_fp_noisy (R=160.0, lam=0.5, sigma_train=0.5)
Zero new hyperparameter tuning; compares directly against results_jepa_v2.json and results_jepa_v3.json.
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
import torch.nn.functional as F

from diag_v3_oracle_halt import mean_std
from run_capture_torque import TEST_SEEDS
from run_experiment import generate_graph_batch, set_seed
from run_jepa_v2 import eval_v2_capture_halt
from run_jepa_v3 import eval_model_both as eval_v3_both
from run_rigorous import (
    BATCH as V2_BATCH,
    MAX_LOOPS as V2_MAX_LOOPS,
    N_NODES as V2_N,
    TRAIN_STEPS as V2_STEPS,
    LoopModel as V2Model,
    evaluate as eval_v2_raw,
    radial_containment as radial_v2,
)
from run_v3 import (
    BATCH as V3_BATCH,
    N_TRAIN as V3_N_TRAIN,
    STEPS as V3_STEPS,
    T_TRAIN as V3_T_TRAIN,
    Model as V3Model,
    make_batch as make_v3_batch,
    radial_containment as radial_v3,
)

HERE = os.path.dirname(os.path.abspath(__file__))
V2_CKPT_DIR = os.path.join(tempfile.gettempdir(), "lenz_v2_jepa_ckpts")
V3_CKPT_DIR = os.path.join(HERE, "v3_ckpts")

K_EXTRA = 4
LAM = 0.5
NOISE_TRAIN_STD = 0.5
V2_LENZ_HP = 30.0
V3_LENZ_HP = 160.0


def train_v2_combo(mode: str, seed: int) -> V2Model:
    set_seed(seed)
    noisy = mode == "lenz_jepa_fp_noisy"
    model = V2Model("lenz_radial", V2_LENZ_HP)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=V2_STEPS, eta_min=3e-4)

    model.train()
    for _ in range(V2_STEPS):
        nxt, snk, _ = generate_graph_batch(V2_BATCH, V2_N, 1, 5)
        T = int(np.random.randint(4, 7))
        B, N = nxt.shape
        pos = torch.arange(N).unsqueeze(0).expand(B, N)
        x = model.prelude(torch.cat([model.pos_emb(pos), model.ptr_emb(nxt)], dim=-1))

        h = x
        for _t in range(T):
            u = model.core(h, x)
            h = h + radial_v2(u, h, x, V2_LENZ_HP)

        z_T = model.coda_norm(h)
        ce_main = F.cross_entropy(model.head(z_T).reshape(-1, V2_N), snk.reshape(-1))
        z_target = z_T.detach()

        mse_sum = 0.0
        for _k in range(K_EXTRA):
            u = model.core(h, x)
            if noisy:
                u = u + torch.randn_like(u) * NOISE_TRAIN_STD
            h = h + radial_v2(u, h, x, V2_LENZ_HP)
            mse_sum = mse_sum + F.mse_loss(model.coda_norm(h), z_target)

        loss = ce_main + LAM * mse_sum / K_EXTRA
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def train_v3_combo(mode: str, seed: int, *, readout_only=False, progress=None) -> V3Model:
    set_seed(seed)
    use_lenz = mode == "lenz_jepa_fp_noisy"
    model = V3Model("lenz_radial" if use_lenz else "baseline", V3_LENZ_HP if use_lenz else None)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=V3_STEPS, eta_min=2e-4)

    lo, hi = V3_T_TRAIN
    model.train()
    for step in range(V3_STEPS):
        xb, yb = make_v3_batch(V3_BATCH, V3_N_TRAIN)
        T = int(np.random.randint(lo, hi + 1))
        x = model.pre(model.emb(xb))

        h = x
        for _t in range(T):
            u = model.core(h, x)
            v = radial_v3(u, h, x, V3_LENZ_HP) if use_lenz else u
            h = h + v

        z_T = model.cn(h)
        ce_main = F.cross_entropy(model.head(z_T).reshape(-1, 2), yb.reshape(-1))
        z_target = z_T.detach()
        if readout_only:
            # Orthonormal rows span both logits. No JEPA gradients into the head.
            basis = torch.linalg.svd(model.head.weight.detach(), full_matrices=False).Vh

        mse_sum = 0.0
        for _k in range(K_EXTRA):
            u = model.core(h, x) + torch.randn_like(h) * NOISE_TRAIN_STD
            v = radial_v3(u, h, x, V3_LENZ_HP) if use_lenz else u
            h = h + v
            z = model.cn(h)
            if readout_only:
                mse_sum = mse_sum + F.linear(z - z_target, basis).square().mean()
            else:
                mse_sum = mse_sum + F.mse_loss(z, z_target)

        loss = ce_main + LAM * mse_sum / K_EXTRA
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if progress and (step == 9 or (step + 1) % 250 == 0):
            progress(step + 1, ce_main.item(), (mse_sum / K_EXTRA).item())

    model.eval()
    return model


def ckpt_path_for(suite: str, mode: str, seed: int) -> str:
    if suite == "v2":
        os.makedirs(V2_CKPT_DIR, exist_ok=True)
        return os.path.join(V2_CKPT_DIR, f"{mode}_seed{seed}.pt")
    os.makedirs(V3_CKPT_DIR, exist_ok=True)
    return os.path.join(V3_CKPT_DIR, f"{mode}_hp0.5_seed{seed}.pt")


def ensure_jobs(jobs):
    script_path = os.path.abspath(__file__)

    def _run(job):
        suite, mode, seed = job
        path = ckpt_path_for(suite, mode, seed)
        if not os.path.exists(path):
            subprocess.run(
                [sys.executable, script_path, "--train-one", "--suite", suite, "--mode", mode, "--seed", str(seed), "--ckpt", path],
                check=True,
                cwd=HERE,
            )
        return job, path

    with ThreadPoolExecutor(max_workers=4) as ex:
        return dict(ex.map(_run, jobs))


def run_v2_suite():
    print("\n=== v2 Combo Suite (R=30.0, lam=0.5, sigma_train=0.5) ===", flush=True)
    v2_modes = ["lenz_jepa_fp", "lenz_jepa_fp_noisy"]
    ckpts = ensure_jobs([("v2", m, s) for m in v2_modes for s in TEST_SEEDS])

    torch.set_num_threads(4)
    set_seed(2026)
    test_clean = generate_graph_batch(512, V2_N, 1, 5)
    test_ood = generate_graph_batch(512, V2_N, 7, 10)

    per_seed = {m: {} for m in v2_modes}
    for m in v2_modes:
        for s in TEST_SEEDS:
            model = V2Model("lenz_radial", V2_LENZ_HP)
            model.load_state_dict(torch.load(ckpts[("v2", m, s)], weights_only=True))
            model.eval()
            per_seed[m][str(s)] = {
                "raw": eval_v2_raw(model, test_clean, test_ood),
                "cap_halt": eval_v2_capture_halt(model, test_clean),
            }

    summary = {"raw": {}, "cap_halt": {}}
    for m in v2_modes:
        c64_m, c64_s = mean_std([per_seed[m][str(s)]["raw"]["clean_acc"][63] for s in TEST_SEEDS])
        n64_m, n64_s = mean_std([per_seed[m][str(s)]["raw"]["noisy_acc"][63] for s in TEST_SEEDS])
        o64_m, o64_s = mean_std([per_seed[m][str(s)]["raw"]["ood_deep_acc"][63] for s in TEST_SEEDS])
        nm_m, nm_s = mean_std([per_seed[m][str(s)]["raw"]["norm"][63] for s in TEST_SEEDS])
        rk_m, _ = mean_std([per_seed[m][str(s)]["raw"]["rank"][63] for s in TEST_SEEDS])
        summary["raw"][m] = {
            "clean_at_64_mean": c64_m, "clean_at_64_std": c64_s,
            "noisy_at_64_mean": n64_m, "noisy_at_64_std": n64_s,
            "ood_at_64_mean": o64_m, "ood_at_64_std": o64_s,
            "norm_at_64_mean": nm_m, "norm_at_64_std": nm_s,
            "rank_at_64_mean": rk_m,
        }
        cc64_m, cc64_s = mean_std([per_seed[m][str(s)]["cap_halt"]["clean_acc"][63] for s in TEST_SEEDS])
        cn64_m, cn64_s = mean_std([per_seed[m][str(s)]["cap_halt"]["noisy_acc"][63] for s in TEST_SEEDS])
        ccf_m, _ = mean_std([per_seed[m][str(s)]["cap_halt"]["clean_cap_frac"][63] for s in TEST_SEEDS])
        cnf_m, _ = mean_std([per_seed[m][str(s)]["cap_halt"]["noisy_cap_frac"][63] for s in TEST_SEEDS])
        summary["cap_halt"][m] = {
            "clean_at_64_mean": cc64_m, "clean_at_64_std": cc64_s, "clean_cap_at_64_mean": ccf_m,
            "noisy_at_64_mean": cn64_m, "noisy_at_64_std": cn64_s, "noisy_cap_at_64_mean": cnf_m,
        }

    # Print unified v2 table (refs from results_jepa_v2.json + new rows)
    v2_ref = json.load(open(os.path.join(HERE, "results_jepa_v2.json"), encoding="utf-8"))["summary"]
    print("\n--- v2 Raw Comparison (seeds 42, 123, 777; T=64) ---", flush=True)
    print(f"{'Method':20s} | {'clean@64':13s} | {'noisy@64':13s} | {'ood@64':13s} | {'norm@64':11s} | {'rank@64':7s}", flush=True)
    print("-" * 88, flush=True)
    for m in ("baseline", "lenz_radial", "jepa_fp", "jepa_fp_noisy"):
        r = v2_ref["raw"][m]
        print(
            f"{m:20s} | {r['clean_at_64_mean']:.3f} +- {r['clean_at_64_std']:.3f} | "
            f"{r['noisy_at_64_mean']:.3f} +- {r['noisy_at_64_std']:.3f} | "
            f"{r['ood_at_64_mean']:.3f} +- {r['ood_at_64_std']:.3f} | "
            f"{r['norm_at_64_mean']:5.1f}+-{r['norm_at_64_std']:4.1f} | {r['rank_at_64_mean']:7.2f}",
            flush=True,
        )
    for m in v2_modes:
        r = summary["raw"][m]
        print(
            f"{m:20s} | {r['clean_at_64_mean']:.3f} +- {r['clean_at_64_std']:.3f} | "
            f"{r['noisy_at_64_mean']:.3f} +- {r['noisy_at_64_std']:.3f} | "
            f"{r['ood_at_64_mean']:.3f} +- {r['ood_at_64_std']:.3f} | "
            f"{r['norm_at_64_mean']:5.1f}+-{r['norm_at_64_std']:4.1f} | {r['rank_at_64_mean']:7.2f}",
            flush=True,
        )

    print("\n--- v2 + Capture & Halt (clean@64 / noisy@64 / cap_noisy@64) ---", flush=True)
    for m in ("lenz_radial", "jepa_fp_noisy"):
        r = v2_ref["cap_halt"][m]
        print(f"{m:20s} | clean={r['clean_at_64_mean']:.3f} | noisy={r['noisy_at_64_mean']:.3f} +- {r['noisy_at_64_std']:.3f} | cap_noisy={r['noisy_cap_at_64_mean']:.3f}", flush=True)
    for m in v2_modes:
        r = summary["cap_halt"][m]
        print(f"{m:20s} | clean={r['clean_at_64_mean']:.3f} | noisy={r['noisy_at_64_mean']:.3f} +- {r['noisy_at_64_std']:.3f} | cap_noisy={r['noisy_cap_at_64_mean']:.3f}", flush=True)

    return {"summary": summary, "per_seed": per_seed}


def run_v3_suite():
    print("\n=== v3 Combo Suite (R=160.0, lam=0.5, sigma_train=0.5) ===", flush=True)
    v3_modes = ["jepa_fp_noisy", "lenz_jepa_fp_noisy"]
    ckpts = ensure_jobs([("v3", m, s) for m in v3_modes for s in TEST_SEEDS])

    torch.set_num_threads(4)
    per_seed = {m: {} for m in v3_modes}
    for m in v3_modes:
        use_lenz = m == "lenz_jepa_fp_noisy"
        for s in TEST_SEEDS:
            ts = time.time()
            model = V3Model("lenz_radial" if use_lenz else "baseline", V3_LENZ_HP if use_lenz else None)
            model.load_state_dict(torch.load(ckpts[("v3", m, s)], weights_only=True))
            model.eval()
            raw_r, cap_r = eval_v3_both(model, "test")
            per_seed[m][str(s)] = {"raw": raw_r, "cap_halt": cap_r}
            print(
                f"[v3 test] {m:20s} seed={s:3d} raw={raw_r['score']:.3f} cap_halt={cap_r['score']:.3f} "
                f"ever24={raw_r['ever_seq_acc_n24']:.3f} ever32={raw_r['ever_seq_acc_n32']:.3f} ({time.time() - ts:.1f}s)",
                flush=True,
            )

    summary = {"raw": {}, "cap_halt": {}}
    for regime in ("raw", "cap_halt"):
        for m in v3_modes:
            sc_m, sc_s = mean_std([per_seed[m][str(s)][regime]["score"] for s in TEST_SEEDS])
            n12_m, n12_s = mean_std([per_seed[m][str(s)][regime]["seq_acc_n12"][95] for s in TEST_SEEDS])
            n24_m, n24_s = mean_std([per_seed[m][str(s)][regime]["seq_acc_n24"][95] for s in TEST_SEEDS])
            n32_m, n32_s = mean_std([per_seed[m][str(s)][regime]["seq_acc_n32"][95] for s in TEST_SEEDS])
            nm_m, nm_s = mean_std([per_seed[m][str(s)][regime]["norm_n24"][95] for s in TEST_SEEDS])
            entry = {
                "score_mean": sc_m, "score_std": sc_s,
                "score_per_seed": [per_seed[m][str(s)][regime]["score"] for s in TEST_SEEDS],
                "n12_at_96_mean": n12_m, "n12_at_96_std": n12_s,
                "n24_at_96_mean": n24_m, "n24_at_96_std": n24_s,
                "n32_at_96_mean": n32_m, "n32_at_96_std": n32_s,
                "norm_n24_at_96_mean": nm_m, "norm_n24_at_96_std": nm_s,
            }
            if regime == "raw":
                for n in (12, 24, 32):
                    em, es = mean_std([per_seed[m][str(s)]["raw"][f"ever_seq_acc_n{n}"] for s in TEST_SEEDS])
                    pm, ps = mean_std([per_seed[m][str(s)]["raw"][f"peak_seq_acc_n{n}"] for s in TEST_SEEDS])
                    entry[f"ever_seq_acc_n{n}_mean"] = em
                    entry[f"ever_seq_acc_n{n}_std"] = es
                    entry[f"peak_seq_acc_n{n}_mean"] = pm
                    entry[f"peak_seq_acc_n{n}_std"] = ps
            summary[regime][m] = entry

    v3_ref = json.load(open(os.path.join(HERE, "results_jepa_v3.json"), encoding="utf-8"))["summary"]
    for regime in ("raw", "cap_halt"):
        print(f"\n--- v3 {regime} Comparison (seeds 42, 123, 777; T=96) ---", flush=True)
        print(f"{'Method':20s} | {'Score':15s} | {'n12@96':13s} | {'n24@96':13s} | {'n32@96':13s} | {'norm24@96':11s}", flush=True)
        print("-" * 100, flush=True)
        for m in ("baseline", "lenz_radial", "jepa_fp"):
            r = v3_ref[regime][m]
            print(
                f"{m:20s} | {r['score_mean']:.3f} +- {r['score_std']:.3f} | {r['n12_at_96_mean']:.3f} +- {r['n12_at_96_std']:.3f} | "
                f"{r['n24_at_96_mean']:.3f} +- {r['n24_at_96_std']:.3f} | {r['n32_at_96_mean']:.3f} +- {r['n32_at_96_std']:.3f} | "
                f"{r['norm_n24_at_96_mean']:5.1f} +- {r['norm_n24_at_96_std']:4.1f}",
                flush=True,
            )
        for m in v3_modes:
            r = summary[regime][m]
            print(
                f"{m:20s} | {r['score_mean']:.3f} +- {r['score_std']:.3f} | {r['n12_at_96_mean']:.3f} +- {r['n12_at_96_std']:.3f} | "
                f"{r['n24_at_96_mean']:.3f} +- {r['n24_at_96_std']:.3f} | {r['n32_at_96_mean']:.3f} +- {r['n32_at_96_std']:.3f} | "
                f"{r['norm_n24_at_96_mean']:5.1f} +- {r['norm_n24_at_96_std']:4.1f}",
                flush=True,
            )

    print("\n--- v3 Raw OOD Ceiling (ever_seq_acc & peak_seq_acc) ---", flush=True)
    for m in ("baseline", "lenz_radial", "jepa_fp"):
        r = v3_ref["raw"][m]
        print(
            f"{m:20s} | ever n12={r['ever_seq_acc_n12_mean']:.3f} n24={r['ever_seq_acc_n24_mean']:.3f} "
            f"n32={r['ever_seq_acc_n32_mean']:.3f} | peak n24={r['peak_seq_acc_n24_mean']:.3f} n32={r['peak_seq_acc_n32_mean']:.3f}",
            flush=True,
        )
    for m in v3_modes:
        r = summary["raw"][m]
        print(
            f"{m:20s} | ever n12={r['ever_seq_acc_n12_mean']:.3f} n24={r['ever_seq_acc_n24_mean']:.3f} "
            f"n32={r['ever_seq_acc_n32_mean']:.3f} | peak n24={r['peak_seq_acc_n24_mean']:.3f} n32={r['peak_seq_acc_n32_mean']:.3f}",
            flush=True,
        )

    return {"summary": summary, "per_seed": per_seed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-one", action="store_true")
    p.add_argument("--suite", type=str)
    p.add_argument("--mode", type=str)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", type=str)
    args = p.parse_args()

    if args.train_one:
        torch.set_num_threads(3)
        ts = time.time()
        if args.suite == "v2":
            m = train_v2_combo(args.mode, args.seed)
        elif args.suite == "v3":
            m = train_v3_combo(args.mode, args.seed)
        else:
            raise ValueError(args.suite)
        torch.save(m.state_dict(), args.ckpt)
        print(f"[train] {args.suite} {args.mode} seed={args.seed} saved in {time.time() - ts:.1f}s", flush=True)
        return

    t0 = time.time()
    print("=== PREREG_jepa_combo.md: Lenz Radial + JEPA FP Complementarity (v2 & v3) ===", flush=True)
    v2_out = run_v2_suite()
    v3_out = run_v3_suite()

    out_path = os.path.join(HERE, "results_jepa_combo.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": TEST_SEEDS,
                "config": {
                    "k_extra": K_EXTRA,
                    "lam": LAM,
                    "noise_train_std": NOISE_TRAIN_STD,
                    "v2_lenz_hp": V2_LENZ_HP,
                    "v3_lenz_hp": V3_LENZ_HP,
                },
                "v2": v2_out,
                "v3": v3_out,
            },
            f,
            indent=2,
        )
    print(f"\nAll done in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
