"""
Diagnostic script for v3 (Prefix-XOR) Oracle Per-Token Halt ceiling and
Capture + Halt error breakdown across test seeds [42, 123, 777].
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from run_capture_torque import TEST_SEEDS
from run_v3 import MAX_LOOPS as V3_MAX_LOOPS, Model as V3Model, make_batch as make_v3_batch, score as score_v3, set_seed

HERE = os.path.dirname(os.path.abspath(__file__))
TAU_COS = 0.99
TAU_P = 0.95
K_REQ = 3


def ensure_v3_checkpoints(seeds):
    ckpt_dir = os.path.join(HERE, "v3_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    run_ct_path = os.path.join(HERE, "run_capture_torque.py")

    def _ensure(seed):
        ckpt_path = os.path.join(ckpt_dir, f"baseline_seed{seed}.pt")
        if not os.path.exists(ckpt_path):
            print(f"[ckpt] Training baseline seed={seed} -> {ckpt_path}", flush=True)
            subprocess.run(
                [sys.executable, run_ct_path, "--train-v3-seed", str(seed), "--ckpt", ckpt_path],
                check=True,
                cwd=HERE,
            )
        return ckpt_path

    with ThreadPoolExecutor(max_workers=len(seeds)) as ex:
        paths = list(ex.map(_ensure, seeds))
    return dict(zip(seeds, paths))


def load_v3_model(ckpt_path: str) -> V3Model:
    model = V3Model("baseline", None)
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def eval_n_modes(model: V3Model, xb: torch.Tensor, yb: torch.Tensor, n: int):
    x = model.pre(model.emb(xb))
    readout_fn = lambda h: model.head(model.cn(h))
    B, N, _ = x.shape
    pos_idx = torch.arange(N, device=x.device).unsqueeze(0).expand(B, N)
    zeros_u = torch.zeros_like(x)

    # 1. baseline
    h = x
    base_seq_acc, base_bit_acc = [], []
    ever_seq_correct = torch.zeros(B, dtype=torch.bool, device=x.device)
    for _ in range(V3_MAX_LOOPS):
        u = model.core(h, x)
        h = h + u
        pred = readout_fn(h).argmax(dim=-1)
        eq = pred == yb
        seq_ok = eq.all(dim=-1)
        ever_seq_correct |= seq_ok
        base_seq_acc.append(seq_ok.float().mean().item())
        base_bit_acc.append(eq.float().mean().item())

    baseline_res = {
        "seq_acc": base_seq_acc,
        "bit_acc": base_bit_acc,
        "ever_seq_acc": float(ever_seq_correct.float().mean().item()),
        "peak_seq_acc": float(max(base_seq_acc)),
    }

    # 2. Capture + Halt variants (capture_both_halt, capture_no_early_halt, oracle_capture_correct)
    def _run_capture_variant(require_after_wf: bool, require_correct: bool, with_breakdown: bool = False):
        h_c = x
        u_prev = None
        streak = torch.zeros(B, N, dtype=torch.long, device=x.device)
        captured = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        halt_step = torch.full((B, N), -1, dtype=torch.long, device=x.device)
        ever_right_after_wf = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        c_seq_acc, c_bit_acc = [], []
        final_eq = None

        for t in range(V3_MAX_LOOPS):
            u = model.core(h_c, x)
            if u_prev is not None:
                cos_u = (u * u_prev).sum(dim=-1) / (u.norm(dim=-1) * u_prev.norm(dim=-1) + 1e-6)
                logits_cur = readout_fn(h_c)
                p_max = logits_cur.softmax(dim=-1).max(dim=-1).values
                cond = (cos_u > TAU_COS) & (p_max > TAU_P)
                streak = torch.where(cond, streak + 1, torch.zeros_like(streak))
                newly_captured = (~captured) & (streak >= K_REQ)
                if require_after_wf:
                    newly_captured = newly_captured & (t >= pos_idx)
                if require_correct:
                    newly_captured = newly_captured & (logits_cur.argmax(dim=-1) == yb)
                halt_step = torch.where(newly_captured, torch.full_like(halt_step, t), halt_step)
                captured = captured | newly_captured
            u_prev = u

            v = torch.where(captured.unsqueeze(-1), zeros_u, u)
            h_c = h_c + v
            pred = readout_fn(h_c).argmax(dim=-1)
            eq = pred == yb
            ever_right_after_wf |= (t >= pos_idx) & eq
            final_eq = eq
            c_seq_acc.append(eq.all(dim=-1).float().mean().item())
            c_bit_acc.append(eq.float().mean().item())

        halted_mask = halt_step >= 0
        mean_hs = float(halt_step[halted_mask].float().mean().item()) if halted_mask.any() else float("nan")
        out = {
            "seq_acc": c_seq_acc,
            "bit_acc": c_bit_acc,
            "mean_halt_step": mean_hs,
            "halt_frac_at_96": float(halted_mask.float().mean().item()),
        }
        if not with_breakdown:
            return out

        early_halted = (halt_step >= 0) & (halt_step < pos_idx)
        after_wf_halted = halt_step >= pos_idx
        unhalted = halt_step == -1
        wrong_tok = ~final_eq
        wrong_seq = ~final_eq.all(dim=-1)

        n_early = int(early_halted.sum().item())
        n_wrong_tok = int(wrong_tok.sum().item())
        n_wrong_seq = int(wrong_seq.sum().item())

        w_early = int((wrong_tok & early_halted).sum().item())
        w_after = int((wrong_tok & after_wf_halted).sum().item())
        w_unh_was_right = int((wrong_tok & unhalted & ever_right_after_wf).sum().item())
        w_unh_never_right = int((wrong_tok & unhalted & (~ever_right_after_wf)).sum().item())
        assert w_early + w_after + w_unh_was_right + w_unh_never_right == n_wrong_tok

        total_tok = float(B * N)
        denom_wtok = float(max(1, n_wrong_tok))
        out["breakdown"] = {
            "frac_halted_before_wf": float(n_early / total_tok),
            "acc_among_halted_before_wf": float(final_eq[early_halted].float().mean().item()) if n_early > 0 else float("nan"),
            "wrong_tok_frac_of_all": float(n_wrong_tok / total_tok),
            "all_tok_wrong_halted_before_wf": float(w_early / total_tok),
            "all_tok_wrong_halted_after_wf": float(w_after / total_tok),
            "all_tok_wrong_unhalted_was_right": float(w_unh_was_right / total_tok),
            "all_tok_wrong_unhalted_never_right": float(w_unh_never_right / total_tok),
            "wrong_halted_before_wf": float(w_early / denom_wtok) if n_wrong_tok > 0 else 0.0,
            "wrong_halted_after_wf": float(w_after / denom_wtok) if n_wrong_tok > 0 else 0.0,
            "wrong_unhalted_was_right": float(w_unh_was_right / denom_wtok) if n_wrong_tok > 0 else 0.0,
            "wrong_unhalted_never_right": float(w_unh_never_right / denom_wtok) if n_wrong_tok > 0 else 0.0,
            "seq_has_early_halt": float((wrong_seq & early_halted.any(dim=-1)).sum().item() / max(1, n_wrong_seq)) if n_wrong_seq > 0 else 0.0,
        }
        return out

    cap_res = _run_capture_variant(require_after_wf=False, require_correct=False, with_breakdown=True)
    cap_no_early_res = _run_capture_variant(require_after_wf=True, require_correct=False)
    oracle_cap_correct_res = _run_capture_variant(require_after_wf=True, require_correct=True)

    # 3. oracle_halt_wavefront and 4. oracle_halt_chain
    def _run_oracle(chain: bool):
        h_o = x
        halted = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        o_halt_step = torch.full((B, N), -1, dtype=torch.long, device=x.device)
        o_seq_acc, o_bit_acc = [], []
        for t in range(V3_MAX_LOOPS):
            u = model.core(h_o, x)
            v = torch.where(halted.unsqueeze(-1), zeros_u, u)
            h_o = h_o + v
            pred = readout_fn(h_o).argmax(dim=-1)
            eq = pred == yb
            o_seq_acc.append(eq.all(dim=-1).float().mean().item())
            o_bit_acc.append(eq.float().mean().item())

            if chain:
                left_ready = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), halted[:, :-1]], dim=1)
                trigger = (t >= pos_idx) & left_ready & eq
            else:
                trigger = (t >= pos_idx) & eq
            newly = (~halted) & trigger
            o_halt_step = torch.where(newly, torch.full_like(o_halt_step, t), o_halt_step)
            halted = halted | newly

        halted_mask = o_halt_step >= 0
        mean_hs = float(o_halt_step[halted_mask].float().mean().item()) if halted_mask.any() else float("nan")
        return {
            "seq_acc": o_seq_acc,
            "bit_acc": o_bit_acc,
            "mean_halt_step": mean_hs,
            "halt_frac_at_96": float(halted_mask.float().mean().item()),
        }

    return {
        "baseline": baseline_res,
        "capture_both_halt": cap_res,
        "capture_no_early_halt": cap_no_early_res,
        "oracle_capture_correct": oracle_cap_correct_res,
        "oracle_halt_wavefront": _run_oracle(chain=False),
        "oracle_halt_chain": _run_oracle(chain=True),
    }


@torch.no_grad()
def evaluate_seed(model: V3Model):
    set_seed(2026)
    modes = [
        "baseline",
        "capture_both_halt",
        "capture_no_early_halt",
        "oracle_capture_correct",
        "oracle_halt_wavefront",
        "oracle_halt_chain",
    ]
    res = {m: {} for m in modes}
    for n in (12, 24, 32):
        xb, yb = make_v3_batch(512, n)
        per_n = eval_n_modes(model, xb, yb, n)
        for m in modes:
            for k, v in per_n[m].items():
                res[m][f"{k}_n{n}"] = v
    for m in modes:
        res[m]["score"] = score_v3(res[m])
    return res


def mean_std(vals):
    arr = np.array(vals, dtype=np.float64)
    return float(np.nanmean(arr)), float(np.nanstd(arr))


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

    modes = [
        "baseline",
        "capture_both_halt",
        "capture_no_early_halt",
        "oracle_capture_correct",
        "oracle_halt_wavefront",
        "oracle_halt_chain",
    ]
    summary = {}
    print("\n=== v3 Oracle Halt Diagnostic (seeds 42, 123, 777; n in {12, 24, 32}; T=96) ===", flush=True)
    print(f"{'Mode':24s} | {'Score':15s} | {'n12@96':13s} | {'n24@96':13s} | {'n32@96':13s}", flush=True)
    print("-" * 88, flush=True)
    for m in modes:
        sc_m, sc_s = mean_std([per_seed[str(s)][m]["score"] for s in TEST_SEEDS])
        n12_m, n12_s = mean_std([per_seed[str(s)][m]["seq_acc_n12"][95] for s in TEST_SEEDS])
        n24_m, n24_s = mean_std([per_seed[str(s)][m]["seq_acc_n24"][95] for s in TEST_SEEDS])
        n32_m, n32_s = mean_std([per_seed[str(s)][m]["seq_acc_n32"][95] for s in TEST_SEEDS])
        summary[m] = {
            "score_mean": sc_m,
            "score_std": sc_s,
            "score_per_seed": [per_seed[str(s)][m]["score"] for s in TEST_SEEDS],
            "n12_at_96_mean": n12_m,
            "n12_at_96_std": n12_s,
            "n24_at_96_mean": n24_m,
            "n24_at_96_std": n24_s,
            "n32_at_96_mean": n32_m,
            "n32_at_96_std": n32_s,
        }
        print(
            f"{m:24s} | {sc_m:.3f} +- {sc_s:.3f} | {n12_m:.3f} +- {n12_s:.3f} | "
            f"{n24_m:.3f} +- {n24_s:.3f} | {n32_m:.3f} +- {n32_s:.3f}",
            flush=True,
        )

    print("\n--- Baseline ever_seq_acc & peak_seq_acc ---", flush=True)
    summary["baseline_extra"] = {}
    for n in (12, 24, 32):
        ev_m, ev_s = mean_std([per_seed[str(s)]["baseline"][f"ever_seq_acc_n{n}"] for s in TEST_SEEDS])
        pk_m, pk_s = mean_std([per_seed[str(s)]["baseline"][f"peak_seq_acc_n{n}"] for s in TEST_SEEDS])
        summary["baseline_extra"][f"n{n}"] = {
            "ever_seq_acc_mean": ev_m, "ever_seq_acc_std": ev_s,
            "peak_seq_acc_mean": pk_m, "peak_seq_acc_std": pk_s,
        }
        print(f"n={n:2d}: ever_seq_acc={ev_m:.3f} +- {ev_s:.3f} | peak_seq_acc={pk_m:.3f} +- {pk_s:.3f}", flush=True)

    print("\n--- Capture + Halt (tau_cos=0.99, tau_p=0.95, K=3) per-token error breakdown at T=96 ---", flush=True)
    bd_keys = [
        "frac_halted_before_wf",
        "acc_among_halted_before_wf",
        "wrong_tok_frac_of_all",
        "wrong_halted_before_wf",
        "wrong_halted_after_wf",
        "wrong_unhalted_was_right",
        "wrong_unhalted_never_right",
        "seq_has_early_halt",
    ]
    summary["capture_breakdown"] = {}
    for n in (12, 24, 32):
        summary["capture_breakdown"][f"n{n}"] = {}
        print(f"[n={n}]", flush=True)
        for k in bd_keys:
            km, ks = mean_std([per_seed[str(s)]["capture_both_halt"][f"breakdown_n{n}"][k] for s in TEST_SEEDS])
            summary["capture_breakdown"][f"n{n}"][k] = {"mean": km, "std": ks}
            print(f"  {k:30s}: {km:.4f} +- {ks:.4f}", flush=True)

    print("\n--- Halt timing (mean_halt_step & halt_frac@96) ---", flush=True)
    summary["oracle_halt_timing"] = {}
    for m in ("capture_both_halt", "capture_no_early_halt", "oracle_capture_correct", "oracle_halt_wavefront", "oracle_halt_chain"):
        summary["oracle_halt_timing"][m] = {}
        for n in (12, 24, 32):
            hm, hs = mean_std([per_seed[str(s)][m][f"mean_halt_step_n{n}"] for s in TEST_SEEDS])
            fm, fs = mean_std([per_seed[str(s)][m][f"halt_frac_at_96_n{n}"] for s in TEST_SEEDS])
            summary["oracle_halt_timing"][m][f"n{n}"] = {
                "mean_halt_step_mean": hm, "mean_halt_step_std": hs,
                "halt_frac_at_96_mean": fm, "halt_frac_at_96_std": fs,
            }
            print(f"{m:22s} n={n:2d}: mean_halt_step={hm:.2f} +- {hs:.2f} | halt_frac@96={fm:.3f} +- {fs:.3f}", flush=True)

    out_path = os.path.join(HERE, "results_v3_oracle_diag.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": TEST_SEEDS, "summary": summary, "per_seed": per_seed}, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
