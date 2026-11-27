"""
v3: Testing Lenz-Looped Transformers where the theory says they should matter.

Why a new task: on the graph task (v2) the loop only drifted in ONE direction and
was solved in ~6 loops, so (a) AC reversal (rho > 0) almost never fired and
(b) simply shrinking step size (step_decay) cost nothing.

Task: Prefix-XOR with strictly LOCAL mixing (each loop only sees neighbours i-1, i, i+1).
  - Information travels one position per loop, so a length-n string needs >= n loops.
    Depth cannot be shortcut by pointer doubling.
  - Each new incoming bit can FLIP the running parity -> the latent state of a position
    may toggle back and forth, which is where AC reversal / limit cycles can appear.
  - Train on n = 12 (T in [12, 16]); test on n = 12 (overthinking, T up to 96) and on
    n = 24 / 32 (length extrapolation: needs 24 / 32+ loops, i.e. 2-3x training depth).

Usage:
  python run_v3.py pilot
  python run_v3.py one --mode lenz_full --hp 30 --seed 0 --split val --out res.json
  python run_v3.py all            (tuning on val + final 3-seed test, parallel)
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

HERE = os.path.dirname(os.path.abspath(__file__))
N_TRAIN = 12
T_TRAIN = (12, 16)
T_TRAIN_LONG = (12, 40)
MAX_LOOPS = 96
STEPS = int(os.environ.get("V3_STEPS", "3000"))
BATCH = 128
D = 64


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def make_batch(b, n):
    x = torch.randint(0, 2, (b, n))
    y = torch.cumsum(x, dim=1) % 2
    return x, y


# ---------------------------------------------------------------------------
# Local-window Transformer block (window = {i-1, i, i+1}, learned relative bias)
# ---------------------------------------------------------------------------
class LocalBlock(nn.Module):
    def __init__(self, d=D, heads=4, d_ff=128):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.inj = nn.Linear(d, d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.rel = nn.Parameter(torch.zeros(heads, 3))
        self.ffn = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, h, x):
        B, N, _ = h.shape
        z = self.n1(h + self.inj(x))
        q, k, v = self.qkv(z).view(B, N, 3, self.h, self.dh).unbind(2)
        pad = torch.zeros_like(k[:, :1])
        k_nb = torch.stack([torch.cat([pad, k[:, :-1]], 1), k, torch.cat([k[:, 1:], pad], 1)], 2)
        v_nb = torch.stack([torch.cat([pad, v[:, :-1]], 1), v, torch.cat([v[:, 1:], pad], 1)], 2)
        sc = (q.unsqueeze(2) * k_nb).sum(-1) / self.dh**0.5  # B,N,3,H
        sc = sc + self.rel.t().unsqueeze(0).unsqueeze(0)
        mask = torch.ones(N, 3, dtype=torch.bool)
        mask[0, 0] = False
        mask[-1, 2] = False
        sc = sc.masked_fill(~mask.view(1, N, 3, 1), -1e9)
        a = sc.softmax(2)
        att = (a.unsqueeze(-1) * v_nb).sum(2).reshape(B, N, -1)
        att = self.o(att)
        f = self.ffn(self.n2(h + att))
        return att + f


def radial_containment(u, h, x, r_scale, phi0=0.85, k_emf=3.5, k_tan=1.8):
    eps = 1e-6
    r = h - x
    rn = r.norm(dim=-1, keepdim=True)
    rh = r / (rn + eps)
    s = (u * rh).sum(-1, keepdim=True)
    u_rad, u_tan = s * rh, u - s * rh
    xi = F.relu(rn / r_scale - phi0)
    return torch.where(s > 0, u_rad * torch.exp(-k_emf * xi**2), u_rad) + u_tan * torch.exp(-k_tan * xi**2)


def ac_eddy_steer(u, v_prev, gamma=0.55, beta=0.25, tau=1.0):
    eps = 1e-6
    cos = (u * v_prev).sum(-1, keepdim=True) / (u.norm(dim=-1, keepdim=True) * v_prev.norm(dim=-1, keepdim=True) + eps)
    rho = F.relu(-cos)
    a = u - v_prev
    an = a.norm(dim=-1, keepdim=True)
    ud = u - (gamma * rho * an / (an + tau)) * a
    vh = v_prev / (v_prev.norm(dim=-1, keepdim=True) + eps)
    p = (ud * vh).sum(-1, keepdim=True)
    perp = ud - p * vh
    q = perp.norm(dim=-1, keepdim=True)
    ph = perp / (q + eps)
    th = beta * rho
    return (p * torch.cos(th) - q * torch.sin(th)) * vh + (p * torch.sin(th) + q * torch.cos(th)) * ph, rho


class Model(nn.Module):
    def __init__(self, mode, hp):
        super().__init__()
        self.mode, self.hp = mode, hp
        self.emb = nn.Embedding(2, D)
        self.pre = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D))
        self.core = LocalBlock()
        if mode == "active_gate":
            self.gate = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, D))
        self.cn = nn.LayerNorm(D)
        self.head = nn.Linear(D, 2)

    def forward(self, xb, T, diag=False):
        x = self.pre(self.emb(xb))
        h, vp = x, None
        d = {"logits": [], "norm": [], "vel": [], "rev": [], "rho": []}
        for t in range(T):
            u = self.core(h, x)
            rho = None
            m = self.mode
            if m in ("baseline", "train_long"):
                v = u
            elif m == "active_gate":
                v = torch.sigmoid(self.gate(torch.cat([h, u], -1))) * u
            elif m == "step_decay":
                v = u * min(1.0, self.hp / (t + 1))
            elif m == "lenz_radial":
                v = radial_containment(u, h, x, self.hp)
            elif m == "lenz_full":
                v = radial_containment(u, h, x, self.hp)
                if vp is not None:
                    v, rho = ac_eddy_steer(v, vp)
            else:
                raise ValueError(m)
            if diag:
                if vp is not None:
                    c = (v * vp).sum(-1) / (v.norm(dim=-1) * vp.norm(dim=-1) + 1e-6)
                    d["rev"].append((c < 0).float().mean().item())
                else:
                    d["rev"].append(0.0)
                d["rho"].append(0.0 if rho is None else (rho > 0.01).float().mean().item())
            h = h + v
            vp = v
            if diag:
                d["logits"].append(self.head(self.cn(h)))
                d["norm"].append(h.norm(dim=-1).mean().item())
                d["vel"].append(v.norm(dim=-1).mean().item())
        return (self.head(self.cn(h)), d) if diag else self.head(self.cn(h))


def train(mode, hp, seed):
    set_seed(seed)
    m = Model(mode, hp)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=2e-4)
    lo, hi = T_TRAIN_LONG if mode == "train_long" else T_TRAIN
    for _ in range(STEPS):
        xb, yb = make_batch(BATCH, N_TRAIN)
        T = np.random.randint(lo, hi + 1)
        loss = F.cross_entropy(m(xb, T).reshape(-1, 2), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
    return m


@torch.no_grad()
def evaluate(m, split):
    m.eval()
    set_seed(1001 if split == "val" else 2026)
    out = {}
    for n in (12, 24, 32):
        xb, yb = make_batch(512, n)
        _, d = m(xb, MAX_LOOPS, diag=True)
        out[f"bit_acc_n{n}"] = [(lg.argmax(-1) == yb).float().mean().item() for lg in d["logits"]]
        out[f"seq_acc_n{n}"] = [(lg.argmax(-1) == yb).all(-1).float().mean().item() for lg in d["logits"]]
        for k in ("norm", "vel", "rev", "rho"):
            out[f"{k}_n{n}"] = d[k]
    return out


def score(r):
    """Pre-registered selection metric: mean sequence accuracy over n in {12,24,32},
    each averaged over T in [n, 96] (loops at or beyond the minimum needed)."""
    s = []
    for n in (12, 24, 32):
        s.append(np.mean(r[f"seq_acc_n{n}"][n - 1:]))
    return float(np.mean(s))


def run_one(mode, hp, seed, split, out):
    torch.set_num_threads(2)
    t0 = time.time()
    r = evaluate(train(mode, hp, seed), split)
    r["score"] = score(r)
    r["time"] = time.time() - t0
    with open(out, "w") as f:
        json.dump(r, f)


def pilot():
    torch.set_num_threads(8)
    t0 = time.time()
    m = train("baseline", None, 0)
    r = evaluate(m, "val")
    print(f"train+eval {time.time() - t0:.0f}s  score={score(r):.3f}")
    for n in (12, 24, 32):
        sa = r[f"seq_acc_n{n}"]
        print(f"n={n}: seq_acc @T=n:{sa[n-1]:.3f} @48:{sa[47]:.3f} @96:{sa[95]:.3f} | "
              f"bit@96:{r[f'bit_acc_n{n}'][95]:.3f} | norm@n:{r[f'norm_n{n}'][n-1]:.1f} norm@96:{r[f'norm_n{n}'][95]:.1f} | "
              f"reversal frac mean(T<=n):{np.mean(r[f'rev_n{n}'][1:n]):.3f} mean(T>n):{np.mean(r[f'rev_n{n}'][n:]):.3f}")


GRIDS = {
    "step_decay": [8.0, 16.0, 32.0],
    "lenz_radial": None,  # filled from pilot (relative to measured |h-x| at T=n)
    "lenz_full": None,
}
MODES = ["baseline", "active_gate", "train_long", "step_decay", "lenz_radial", "lenz_full"]


def run_all(lenz_grid, workers=6):
    GRIDS["lenz_radial"] = lenz_grid
    GRIDS["lenz_full"] = lenz_grid
    tmp = os.path.join(HERE, "v3_runs")
    os.makedirs(tmp, exist_ok=True)

    def launch(job):
        mode, hp, seed, split = job
        out = os.path.join(tmp, f"{split}_{mode}_{hp}_{seed}.json")
        if not os.path.exists(out):
            cmd = [sys.executable, os.path.join(HERE, "run_v3.py"), "one", "--mode", mode,
                   "--seed", str(seed), "--split", split, "--out", out]
            if hp is not None:
                cmd += ["--hp", str(hp)]
            subprocess.run(cmd, check=True)
        with open(out) as f:
            r = json.load(f)
        print(f"[{split}] {mode:12s} hp={hp} seed={seed} score={r['score']:.4f} ({r['time']:.0f}s)", flush=True)
        return job, r

    # Phase 1: tuning on validation (train seed 0)
    tune_jobs = [(m, hp, 0, "val") for m, g in GRIDS.items() for hp in g]
    with ThreadPoolExecutor(workers) as ex:
        tune = list(ex.map(launch, tune_jobs))
    best = {}
    for m, g in GRIDS.items():
        sc = {hp: r["score"] for (mm, hp, _, _), r in tune if mm == m}
        best[m] = max(sc, key=sc.get)
        print(f"[tune] {m} scores={sc} -> best {best[m]}", flush=True)

    # Phase 2: test, 3 seeds, once
    test_jobs = [(m, best.get(m), s, "test") for m in MODES for s in (42, 123, 777)]
    with ThreadPoolExecutor(workers) as ex:
        test = list(ex.map(launch, test_jobs))
    res = {}
    for m in MODES:
        runs = [r for (mm, _, _, _), r in test if mm == m]
        agg = {"hp": best.get(m)}
        for k in runs[0]:
            if isinstance(runs[0][k], list):
                a = np.array([r[k] for r in runs])
                agg[k + "_mean"], agg[k + "_std"] = a.mean(0).tolist(), a.std(0).tolist()
        agg["score_per_seed"] = [r["score"] for r in runs]
        res[m] = agg
    with open(os.path.join(HERE, "results_v3.json"), "w") as f:
        json.dump({"best_hp": best, "grids": GRIDS, "results": res}, f)
    print("saved results_v3.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--mode")
    ap.add_argument("--hp", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out")
    ap.add_argument("--lenz_grid", default="")
    a = ap.parse_args()
    if a.cmd == "pilot":
        pilot()
    elif a.cmd == "one":
        run_one(a.mode, a.hp, a.seed, a.split, a.out)
    elif a.cmd == "all":
        run_all([float(v) for v in a.lenz_grid.split(",")])
