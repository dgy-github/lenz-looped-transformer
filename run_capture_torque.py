"""
Pre-registered test of Automatic Capture + 137.5 deg Torque on BOTH v2 (graph) and v3 (prefix-XOR).
- Trains untreated baseline models only (1 val seed=0, 3 test seeds=42,123,777).
- Evaluates inference-only per-token Capture triggers:
    1. capture_drift_torque: direction lock cos(u_t, u_{t-1}) > tau_cos for K steps -> 137.5 deg torque
    2. capture_both_torque:  direction lock + readout sharpness p_max > tau_p for K steps -> 137.5 deg torque
    3. capture_both_halt:    same Capture trigger -> halt (v = 0), to isolate Capture vs. Torque
- Uses parallel workers for the 4 v3 baseline training runs.
"""

import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from run_experiment import generate_graph_batch, set_seed
from run_rigorous import LoopModel, MAX_LOOPS as V2_MAX_LOOPS, N_NODES as V2_N, NOISE_STD, train as train_v2
from run_torque import rotate_pairs
from run_v3 import MAX_LOOPS as V3_MAX_LOOPS, Model as V3Model, make_batch as make_v3_batch, score as score_v3, train as train_v3

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN_RAD = math.radians(360.0 * (1.0 - 1.0 / ((1.0 + 5.0**0.5) / 2.0)))

DRIFT_GRID = [(0.95, 2), (0.98, 2), (0.99, 3)]
BOTH_GRID = [(0.95, 0.90, 2), (0.98, 0.95, 2), (0.99, 0.95, 3)]
TEST_SEEDS = [42, 123, 777]


def rotate_pairs_per_token(z: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """
    z: (B, N, D), angles: (B, N, 1) radians.
    Exact block-2x2 Givens rotation per token.
    """
    c = torch.cos(angles)
    s = torch.sin(angles)
    z0 = z[..., 0::2]
    z1 = z[..., 1::2]
    out = torch.empty_like(z)
    out[..., 0::2] = c * z0 - s * z1
    out[..., 1::2] = s * z0 + c * z1
    return out


@torch.no_grad()
def run_capture_loop(
    core_fn,
    readout_fn,
    x: torch.Tensor,
    n_loops: int,
    mode: str,
    tau_cos: float = 0.98,
    tau_p: float = 0.95,
    k_req: int = 2,
    noise_std: float = 0.0,
):
    """
    Generic inference-only per-token Capture loop.
    Returns step-by-step logits, norms, and capture fraction.
    """
    B, N, _ = x.shape
    h = x
    u_prev = None
    streak = torch.zeros(B, N, dtype=torch.long)
    captured = torch.zeros(B, N, dtype=torch.bool)
    k_torq = torch.zeros(B, N, 1, dtype=x.dtype)

    if noise_std > 0:
        torch.manual_seed(9999)

    step_logits, norms, cap_fracs = [], [], []

    for _ in range(n_loops):
        u = core_fn(h, x)
        if noise_std > 0:
            u = u + torch.randn_like(u) * noise_std

        if mode != "baseline":
            # Compute per-token brittleness (direction lock) & sharpness
            if u_prev is not None:
                cos_u = (u * u_prev).sum(dim=-1) / (u.norm(dim=-1) * u_prev.norm(dim=-1) + 1e-6)
                cond = cos_u > tau_cos
                if mode in ("capture_both_torque", "capture_both_halt"):
                    p_max = readout_fn(h).softmax(dim=-1).max(dim=-1).values
                    cond = cond & (p_max > tau_p)
                streak = torch.where(cond, streak + 1, torch.zeros_like(streak))
                captured = captured | (streak >= k_req)
            u_prev = u

            if mode in ("capture_drift_torque", "capture_both_torque"):
                cap_f = captured.unsqueeze(-1).to(x.dtype)
                k_torq = k_torq + cap_f
                u_rot = rotate_pairs_per_token(u, k_torq * GOLDEN_RAD)
                v = torch.where(captured.unsqueeze(-1), u_rot, u)
            elif mode == "capture_both_halt":
                v = torch.where(captured.unsqueeze(-1), torch.zeros_like(u), u)
            else:
                raise ValueError(mode)
        else:
            v = u

        h = h + v
        step_logits.append(readout_fn(h))
        norms.append(h.norm(dim=-1).mean().item())
        cap_fracs.append(captured.float().mean().item())

    return step_logits, norms, cap_fracs


# ---------------------------------------------------------------------------
# v2 (Graph) evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_v2_model(model: LoopModel, data, mode: str, hp=None, noise_std: float = 0.0):
    model.eval()
    nxt, snk, _ = data
    B, N = nxt.shape
    pos = torch.arange(N).unsqueeze(0).expand(B, N)
    x = model.prelude(torch.cat([model.pos_emb(pos), model.ptr_emb(nxt)], dim=-1))

    tau_cos, tau_p, k_req = 0.98, 0.95, 2
    if mode == "capture_drift_torque":
        tau_cos, k_req = hp
    elif mode in ("capture_both_torque", "capture_both_halt"):
        tau_cos, tau_p, k_req = hp

    logits, norms, cap_fracs = run_capture_loop(
        model.core, model.readout, x, V2_MAX_LOOPS, mode, tau_cos, tau_p, k_req, noise_std
    )
    accs = [(lg.argmax(-1) == snk).float().mean().item() for lg in logits]
    return {"acc": accs, "norm": norms, "cap_frac": cap_fracs}


def run_v2_suite():
    print("\n================ V2 GRAPH SUITE ================", flush=True)
    set_seed(1001)
    val_data = generate_graph_batch(512, V2_N, 1, 5)
    set_seed(2026)
    test_data = generate_graph_batch(512, V2_N, 1, 5)

    # Train 1 val model + 3 test models
    val_model = train_v2("baseline", None, seed=0)
    test_models = [train_v2("baseline", None, seed=s) for s in TEST_SEEDS]

    # Tune on val split (mean clean acc T=6..64)
    best_hp = {}
    for mode, grid in [
        ("capture_drift_torque", DRIFT_GRID),
        ("capture_both_torque", BOTH_GRID),
        ("capture_both_halt", BOTH_GRID),
    ]:
        scores = {}
        for hp in grid:
            r = eval_v2_model(val_model, val_data, mode, hp, 0.0)
            scores[str(hp)] = float(np.mean(r["acc"][5:]))
        best_hp[mode] = max(grid, key=lambda g: scores[str(g)])
        print(f"[v2 tune] {mode:22s} scores={scores} -> best={best_hp[mode]}", flush=True)

    out = {"best_hp": {k: list(v) for k, v in best_hp.items()}, "results": {}}
    for mode in ["baseline", "capture_drift_torque", "capture_both_torque", "capture_both_halt"]:
        hp = best_hp.get(mode)
        for nlabel, nstd in [("clean", 0.0), ("noisy", NOISE_STD)]:
            runs = [eval_v2_model(m, test_data, mode, hp, nstd) for m in test_models]
            agg = {}
            for k in ("acc", "norm", "cap_frac"):
                a = np.array([r[k] for r in runs])
                agg[k + "_mean"], agg[k + "_std"] = a.mean(0).tolist(), a.std(0).tolist()
            out["results"][f"{mode}_{nlabel}"] = agg
            print(
                f"[v2 test] {mode:22s} ({nlabel:5s}) @6={agg['acc_mean'][5]:.3f} "
                f"@32={agg['acc_mean'][31]:.3f} @64={agg['acc_mean'][63]:.3f}+-{agg['acc_std'][63]:.3f} "
                f"norm@64={agg['norm_mean'][63]:.1f} cap@6={agg['cap_frac_mean'][5]:.2f} cap@16={agg['cap_frac_mean'][15]:.2f}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# v3 (Prefix-XOR) evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_v3_model(model: V3Model, split: str, mode: str, hp=None):
    model.eval()
    set_seed(1001 if split == "val" else 2026)

    tau_cos, tau_p, k_req = 0.98, 0.95, 2
    if mode == "capture_drift_torque":
        tau_cos, k_req = hp
    elif mode in ("capture_both_torque", "capture_both_halt"):
        tau_cos, tau_p, k_req = hp

    out = {}
    readout_fn = lambda h: model.head(model.cn(h))
    for n in (12, 24, 32):
        xb, yb = make_v3_batch(512, n)
        x = model.pre(model.emb(xb))
        logits, norms, cap_fracs = run_capture_loop(
            model.core, readout_fn, x, V3_MAX_LOOPS, mode, tau_cos, tau_p, k_req, 0.0
        )
        out[f"seq_acc_n{n}"] = [(lg.argmax(-1) == yb).all(-1).float().mean().item() for lg in logits]
        out[f"norm_n{n}"] = norms
        out[f"cap_n{n}"] = cap_fracs
    out["score"] = score_v3(out)
    return out


def train_and_save_v3(seed: int, ckpt_path: str):
    torch.set_num_threads(3)
    ts = time.time()
    m = train_v3("baseline", None, seed)
    torch.save(m.state_dict(), ckpt_path)
    print(f"[v3 train] baseline seed={seed} saved in {time.time() - ts:.0f}s", flush=True)


def run_v3_suite():
    print("\n================ V3 PREFIX-XOR SUITE ================", flush=True)
    ckpt_dir = os.path.join(HERE, "v3_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    all_seeds = [0] + TEST_SEEDS

    def ensure_ckpt(s):
        p = os.path.join(ckpt_dir, f"baseline_seed{s}.pt")
        if not os.path.exists(p):
            subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--train-v3-seed", str(s), "--ckpt", p],
                check=True,
            )
        return p

    with ThreadPoolExecutor(max_workers=4) as ex:
        ckpts = dict(zip(all_seeds, list(ex.map(ensure_ckpt, all_seeds))))

    def load_v3(s):
        m = V3Model("baseline", None)
        m.load_state_dict(torch.load(ckpts[s], weights_only=True))
        m.eval()
        return m

    val_m = load_v3(0)
    test_ms = [load_v3(s) for s in TEST_SEEDS]

    best_hp = {}
    for mode, grid in [
        ("capture_drift_torque", DRIFT_GRID),
        ("capture_both_torque", BOTH_GRID),
        ("capture_both_halt", BOTH_GRID),
    ]:
        scores = {}
        for hp in grid:
            r = eval_v3_model(val_m, "val", mode, hp)
            scores[str(hp)] = r["score"]
        best_hp[mode] = max(grid, key=lambda g: scores[str(g)])
        print(f"[v3 tune] {mode:22s} scores={scores} -> best={best_hp[mode]}", flush=True)

    out = {"best_hp": {k: list(v) for k, v in best_hp.items()}, "results": {}}
    for mode in ["baseline", "capture_drift_torque", "capture_both_torque", "capture_both_halt"]:
        hp = best_hp.get(mode)
        runs = [eval_v3_model(m, "test", mode, hp) for m in test_ms]
        sc = np.array([r["score"] for r in runs])
        agg = {"score_mean": float(sc.mean()), "score_std": float(sc.std()), "score_per_seed": sc.tolist()}
        for k in runs[0]:
            if isinstance(runs[0][k], list):
                a = np.array([r[k] for r in runs])
                agg[k + "_mean"], agg[k + "_std"] = a.mean(0).tolist(), a.std(0).tolist()
        out["results"][mode] = agg
        print(
            f"[v3 test] {mode:22s} score={sc.mean():.3f}+-{sc.std():.3f} | "
            f"n12@96={agg['seq_acc_n12_mean'][95]:.3f} n24@96={agg['seq_acc_n24_mean'][95]:.3f} "
            f"n32@96={agg['seq_acc_n32_mean'][95]:.3f} | norm_n24@96={agg['norm_n24_mean'][95]:.1f} "
            f"cap_n24@24={agg['cap_n24_mean'][23]:.2f} cap_n24@48={agg['cap_n24_mean'][47]:.2f}",
            flush=True,
        )
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--train-v3-seed":
        train_and_save_v3(int(sys.argv[2]), sys.argv[4])
        return

    t0 = time.time()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    v2_out = run_v2_suite()
    v3_out = run_v3_suite()

    out_path = os.path.join(HERE, "results_capture_torque.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"v2": v2_out, "v3": v3_out}, f)
    print(f"\nAll done in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
