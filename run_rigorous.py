"""
Rigorous re-evaluation of Lenz-Looped Transformers.

Fixes the methodological problems of the first version:
  1. Simple baselines: norm clipping, step-size decay, training with longer loops,
     and early stopping at T_train (reported as a reference line).
  2. Ablation: Lenz radial-only vs. Lenz full (radial + AC eddy + skew steering),
     plus direct measurement of how often the AC mechanism actually fires (rho > 0).
  3. Fair tuning: every method with a hyperparameter gets the same 3-point grid,
     selected on a SEPARATE validation set (different graph seed, different train seed).
     The test set is touched exactly once, after selection.

Usage:  python run_rigorous.py
Output: results_rigorous.json
"""

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_experiment import SharedTransformerBlock, generate_graph_batch, set_seed

N_NODES = 16
MAX_LOOPS = 64
NOISE_STD = 1.5
TRAIN_STEPS = 600
BATCH = 128


# ---------------------------------------------------------------------------
# Loop controllers
# ---------------------------------------------------------------------------
def radial_containment(u, h, x, r_scale, phi0=0.85, k_emf=3.5, k_tan=1.8):
    eps = 1e-6
    r = h - x
    r_norm = r.norm(dim=-1, keepdim=True)
    r_hat = r / (r_norm + eps)
    s = (u * r_hat).sum(dim=-1, keepdim=True)
    u_rad = s * r_hat
    u_tan = u - u_rad
    xi = F.relu(r_norm / r_scale - phi0)
    a_rad = torch.exp(-k_emf * xi**2)
    a_tan = torch.exp(-k_tan * xi**2)
    return torch.where(s > 0, u_rad * a_rad, u_rad) + u_tan * a_tan


def ac_eddy_steer(u, v_prev, gamma=0.55, beta=0.25, tau=1.0):
    """Returns (v, rho). rho = ReLU(-cos(u, v_prev)); everything is identity when rho = 0."""
    eps = 1e-6
    cos = (u * v_prev).sum(-1, keepdim=True) / (u.norm(dim=-1, keepdim=True) * v_prev.norm(dim=-1, keepdim=True) + eps)
    rho = F.relu(-cos)
    a = u - v_prev
    a_norm = a.norm(dim=-1, keepdim=True)
    u_d = u - (gamma * rho * a_norm / (a_norm + tau)) * a
    v_hat = v_prev / (v_prev.norm(dim=-1, keepdim=True) + eps)
    p = (u_d * v_hat).sum(-1, keepdim=True)
    perp = u_d - p * v_hat
    q = perp.norm(dim=-1, keepdim=True)
    perp_hat = perp / (q + eps)
    th = beta * rho
    v = (p * torch.cos(th) - q * torch.sin(th)) * v_hat + (p * torch.sin(th) + q * torch.cos(th)) * perp_hat
    return v, rho


class LoopModel(nn.Module):
    def __init__(self, mode, hp=None, d_model=64, n_heads=4, d_ff=128):
        super().__init__()
        self.mode = mode
        self.hp = hp
        self.pos_emb = nn.Embedding(N_NODES, d_model)
        self.ptr_emb = nn.Embedding(N_NODES, d_model)
        self.prelude = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.core = SharedTransformerBlock(d_model, n_heads, d_ff)
        if mode == "active_gate":
            self.meta_gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.coda_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_NODES)

    def readout(self, h):
        return self.head(self.coda_norm(h))

    def forward(self, nxt, n_loops, diag=False, noise_std=0.0):
        B, N = nxt.shape
        pos = torch.arange(N).unsqueeze(0).expand(B, N)
        x = self.prelude(torch.cat([self.pos_emb(pos), self.ptr_emb(nxt)], dim=-1))
        h, v_prev = x, None
        d = {"logits": [], "norm": [], "vel": [], "rank": [], "rho_mean": [], "rho_frac": []}
        for t in range(n_loops):
            u = self.core(h, x)
            if noise_std > 0:
                u = u + torch.randn_like(u) * noise_std
            rho = None
            m = self.mode
            if m in ("baseline", "train_long"):
                v = u
            elif m == "active_gate":
                v = torch.sigmoid(self.meta_gate(torch.cat([h, u], -1))) * u
            elif m == "norm_clip":
                r_new = h + u - x
                rn = r_new.norm(dim=-1, keepdim=True)
                r_new = r_new * torch.clamp(self.hp / (rn + 1e-6), max=1.0)
                v = x + r_new - h
            elif m == "step_decay":
                v = u * min(1.0, self.hp / (t + 1))
            elif m == "lenz_radial":
                v = radial_containment(u, h, x, self.hp)
            elif m == "lenz_full":
                v = radial_containment(u, h, x, self.hp)
                if v_prev is not None:
                    v, rho = ac_eddy_steer(v, v_prev)
            else:
                raise ValueError(m)
            h = h + v
            v_prev = v
            if diag:
                d["logits"].append(self.readout(h))
                d["norm"].append(h.norm(dim=-1).mean().item())
                d["vel"].append(v.norm(dim=-1).mean().item())
                Hs = h[:16] - h[:16].mean(1, keepdim=True)
                s = torch.linalg.svdvals(Hs)
                p = s / (s.sum(-1, keepdim=True) + 1e-8)
                d["rank"].append(torch.exp(-(p * torch.log(p + 1e-8)).sum(-1)).mean().item())
                if rho is not None:
                    d["rho_mean"].append(rho.mean().item())
                    d["rho_frac"].append((rho > 0.01).float().mean().item())
                else:
                    d["rho_mean"].append(0.0)
                    d["rho_frac"].append(0.0)
        return (self.readout(h), d) if diag else self.readout(h)


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def train(mode, hp, seed):
    set_seed(seed)
    model = LoopModel(mode, hp)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_STEPS, eta_min=3e-4)
    t_lo, t_hi = (4, 24) if mode == "train_long" else (4, 6)
    model.train()
    for _ in range(TRAIN_STEPS):
        nxt, snk, _ = generate_graph_batch(BATCH, N_NODES, 1, 5)
        T = np.random.randint(t_lo, t_hi + 1)
        loss = F.cross_entropy(model(nxt, T).reshape(-1, N_NODES), snk.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def evaluate(model, clean, ood):
    model.eval()
    out = {}
    nxt, snk, _ = clean
    _, d = model(nxt, MAX_LOOPS, diag=True)
    out["clean_acc"] = [(lg.argmax(-1) == snk).float().mean().item() for lg in d["logits"]]
    for k in ("norm", "vel", "rank", "rho_mean", "rho_frac"):
        out[k] = d[k]
    torch.manual_seed(9999)
    _, dn = model(nxt, MAX_LOOPS, diag=True, noise_std=NOISE_STD)
    out["noisy_acc"] = [(lg.argmax(-1) == snk).float().mean().item() for lg in dn["logits"]]
    nxt_o, snk_o, dep_o = ood
    _, do = model(nxt_o, MAX_LOOPS, diag=True)
    deep = dep_o >= 7
    out["ood_deep_acc"] = [(lg.argmax(-1)[deep] == snk_o[deep]).float().mean().item() for lg in do["logits"]]
    return out


def selection_score(res):
    # Mean clean accuracy over the deep-loop regime T = 6..64 (what the method claims to fix)
    return float(np.mean(res["clean_acc"][5:]))


GRIDS = {
    "lenz_radial": [30.0, 42.0, 60.0],
    "lenz_full": [30.0, 42.0, 60.0],
    "norm_clip": [30.0, 45.0, 60.0],
    "step_decay": [3.0, 6.0, 12.0],
}
MODES = ["baseline", "active_gate", "train_long", "norm_clip", "step_decay", "lenz_radial", "lenz_full"]


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))

    set_seed(1001)
    val_clean = generate_graph_batch(512, N_NODES, 1, 5)
    val_ood = generate_graph_batch(512, N_NODES, 7, 10)
    set_seed(2026)
    test_clean = generate_graph_batch(512, N_NODES, 1, 5)
    test_ood = generate_graph_batch(512, N_NODES, 7, 10)

    # ---- Phase 1: hyperparameter selection on validation set (train seed 0) ----
    best_hp, tuning_log = {}, {}
    for mode, grid in GRIDS.items():
        tuning_log[mode] = {}
        for hp in grid:
            m = train(mode, hp, seed=0)
            sc = selection_score(evaluate(m, val_clean, val_ood))
            tuning_log[mode][str(hp)] = sc
            print(f"[tune] {mode:12s} hp={hp:5.1f} val_score={sc:.4f}", flush=True)
        best_hp[mode] = max(grid, key=lambda g: tuning_log[mode][str(g)])
        print(f"[tune] -> {mode} best hp = {best_hp[mode]}", flush=True)

    # ---- Phase 2: final test, 3 seeds, test set touched once ----
    seeds = [42, 123, 777]
    results = {}
    for mode in MODES:
        hp = best_hp.get(mode)
        runs = []
        for s in seeds:
            ts = time.time()
            r = evaluate(train(mode, hp, s), test_clean, test_ood)
            runs.append(r)
            print(
                f"[test] {mode:12s} seed={s} acc@6={r['clean_acc'][5]:.3f} @32={r['clean_acc'][31]:.3f} "
                f"@64={r['clean_acc'][63]:.3f} noisy@64={r['noisy_acc'][63]:.3f} ood@64={r['ood_deep_acc'][63]:.3f} "
                f"norm@64={r['norm'][63]:.1f} rank@64={r['rank'][63]:.2f} rho_frac_mean={np.mean(r['rho_frac']):.4f} "
                f"({time.time() - ts:.0f}s)",
                flush=True,
            )
        agg = {"hp": hp, "per_seed": runs}
        for k in runs[0]:
            arr = np.array([r[k] for r in runs])
            agg[k + "_mean"] = arr.mean(0).tolist()
            agg[k + "_std"] = arr.std(0).tolist()
        results[mode] = agg

    with open(os.path.join(here, "results_rigorous.json"), "w", encoding="utf-8") as f:
        json.dump({"best_hp": best_hp, "tuning": tuning_log, "results": results}, f)
    print(f"Done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
