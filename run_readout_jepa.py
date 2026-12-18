"""Paired noisy JEPA comparison. Run with python run_readout_jepa.py."""
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from run_jepa_combo import (train_v3_combo, eval_v3_both, V3_STEPS, TEST_SEEDS,
                            LAM, NOISE_TRAIN_STD, K_EXTRA)

ROOT = Path(__file__).resolve().parent
SAVE = ROOT / "v3_ckpts" / f"readout_{V3_STEPS}"


def run(job):
    torch.set_num_threads(1)
    seed, mode = job
    start = time.monotonic()
    name = f"{mode}_{seed}"

    def report(step, ce, mse):
        print(name, step, round(time.monotonic()-start, 1), ce, mse, flush=True)

    model = train_v3_combo("jepa_fp_noisy", seed, readout_only=mode=="readout", progress=report)
    ckpt = SAVE / (name + ".pt")
    torch.save(model.state_dict(), ckpt)
    raw, halt = eval_v3_both(model, "test")
    row = dict(seed=seed, mode=mode, raw=raw["score"], halt=halt["score"],
               ever32=raw["ever_seq_acc_n32"], raw32=raw["seq_acc_n32"][-1],
               halt32=halt["seq_acc_n32"][-1], norm24=raw["norm_n24"][-1],
               sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())
    (SAVE / (name + ".json")).write_text(json.dumps(row, indent=2))
    print(row, flush=True)
    return row


if __name__ == "__main__":
    SAVE.mkdir(exist_ok=True, parents=True)
    jobs = [(s, m) for s in TEST_SEEDS for m in ("full", "readout")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run, jobs))
    summary = {}
    for metric in ("raw", "halt", "ever32", "raw32", "halt32", "norm24"):
        a, b = np.array([r[metric] for r in rows]).reshape(-1, 2).T
        summary[metric] = {m: [float(x.mean()), float(x.std())] for m,x in
                           zip(("full","readout","readout_minus_full"),(a,b,b-a))}
    result = dict(steps=V3_STEPS, torch=torch.__version__, threads=1, K=K_EXTRA,
                  lam=LAM, sigma=NOISE_TRAIN_STD, runs=rows, mean_std=summary)
    path = ROOT / "results_readout_jepa.json" if V3_STEPS == 3000 else SAVE / "pilot.json"
    path.write_text(json.dumps(result, indent=2))
    print(summary)
