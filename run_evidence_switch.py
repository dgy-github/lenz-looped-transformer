"""Persistent replacement of first three bits without resetting recurrent state."""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import torch
from run_v3 import Model

ROOT = Path(__file__).resolve().parent
B, N, WINDOW = 512, 12, 8


def count(x):
    return int(x.sum())


@torch.inference_mode()
def evaluate(job):
    row, last = job
    torch.set_num_threads(1)
    name = f"{row['mode']}_{row['seed']}"
    path = ROOT / "v3_ckpts" / "readout_3000" / (name + ".pt")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(name)
    m = Model("baseline", None)
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    # Sample without replacement. All models see the same input pairs.
    ids = torch.randperm(2**N, generator=torch.Generator().manual_seed(2026))[:B]
    a = (ids[:, None] >> torch.arange(N)) & 1
    b = a.clone()
    if last:
        b[:, -1:] ^= 1
    else:
        b[:, :3] ^= 1
    ya, yb = [u.cumsum(1) % 2 for u in (a, b)]
    assert ((ya != yb).sum(1) == (1 if last else 11)).all()
    xa, xb = [m.pre(m.emb(u)) for u in (a, b)]

    def roll(h, x, steps):
        old, new, steady = [], [], []
        z = m.cn(h)
        for _ in range(steps):
            h = h + m.core(h, x)
            prev, z = z, m.cn(h)
            pred = m.head(z).argmax(-1)
            old.append((pred == ya).all(1))
            new.append((pred == yb).all(1))
            steady.append((torch.nn.functional.cosine_similarity(z, prev, dim=-1) >= .999).all(1))
        return h, torch.stack(old), torch.stack(new), torch.stack(steady)

    def end(mask):
        return mask[-WINDOW:].all(0)

    _, _, fresh, fresh_stable = roll(xb, xb, 96)
    out = dict(name=name, fresh_correct=count(end(fresh)), fresh_stable=count(end(fresh & fresh_stable)))
    for t in (32, 96):
        h, correct, _, settled = roll(xa, xa, t)
        eligible = end(correct & settled)
        paired = eligible & end(fresh & fresh_stable)
        _, control, accidental, _ = roll(h, xa, 96)
        _, old, new, stable = roll(h, xb, 96)
        ever = (new & stable).unfold(0, WINDOW, 1).all(-1).any(0)
        stats = dict(old_correct=count(end(correct)), eligible=count(eligible),
                     paired=count(paired), control_old=count(paired & end(control)),
                     control_new=count(paired & end(accidental)),
                     switch_vs_control=count(paired & end(control) & end(new & stable)),
                     ever_new=count(paired & new.any(0)), stable_window=count(paired & ever),
                     final_new=count(paired & end(new)), final_stable=count(paired & end(new & stable)),
                     final_old=count(paired & end(old)), left_old=count(paired & (~old).any(0)),
                     all_eligible_stable=count(eligible & end(new & stable)),
                     correct_only_switch=count(end(correct) & end(fresh) & end(new)),
                     correct_only_pairs=count(end(correct) & end(fresh)),
                     new_by_step=[count(paired & v) for v in new])
        out[str(t)] = stats
        print(name, t, {k:v for k,v in stats.items() if k != "new_by_step"}, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--last", action="store_true")
    last = parser.parse_args().last
    rows = json.loads((ROOT / "results_readout_jepa.json").read_text())["runs"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        runs = list(pool.map(evaluate, [(r, last) for r in rows]))
    (ROOT / ("results_evidence_last.json" if last else "results_evidence_switch.json")).write_text(json.dumps(dict(
        last_only=last, torch=torch.__version__, batch=B, length=N, window=WINDOW, runs=runs), indent=2))
