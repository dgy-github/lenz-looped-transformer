"""Train missing Phase A controls. Reuse the published noisy JEPA weights."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from run_v3 import Model, make_batch, set_seed, BATCH, N_TRAIN, T_TRAIN


def train_mode(method, hp, seed, steps):
    set_seed(seed)
    model = Model(method, hp)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    resume = OUT / f"{method}_{seed}.resume"
    start = 0
    if resume.exists():
        saved = torch.load(resume, weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sch.load_state_dict(saved["sch"])
        torch.set_rng_state(saved["torch"])
        name, keys, pos, has, cached = saved["np"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has, cached))
        start = saved["step"]
    for i in range(start,steps):
        x,y = make_batch(BATCH,N_TRAIN)
        t = int(np.random.randint(T_TRAIN[0],T_TRAIN[1]+1))
        loss = torch.nn.functional.cross_entropy(model(x,t).reshape(-1,2),y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        sch.step()
        if (i+1)%100 == 0 or i==9:
            state = list(np.random.get_state())
            state[1] = state[1].tolist()
            tmp = resume.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),
                            torch=torch.get_rng_state(),np=state,step=i+1),tmp)
            tmp.replace(resume)
            print(method,seed,i+1,loss.item(),flush=True)
    return model.eval()

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v3_ckpts" / "selective_a"
SEEDS = (42, 123, 777)
METHODS = ("baseline", "lenz_radial", "jepa_fp_noisy")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(job):
    method, seed = job
    torch.set_num_threads(1)
    tag = f"{method}_{seed}"
    meta = OUT / (tag + ".json")
    if meta.exists():
        info = json.loads(meta.read_text())
        if digest(ROOT / info["path"]) != info["sha256"]:
            raise ValueError(tag)
        return info
    if method == METHODS[2]:
        p = ROOT / "v3_ckpts/readout_3000" / f"full_{seed}.pt"
        runs = json.loads((ROOT / "results_readout_jepa.json").read_text())["runs"]
        if not any(r["mode"] == "full" and r["seed"] == seed and r["sha256"] == digest(p) for r in runs):
            raise ValueError(tag)
    else:
        print("Training", tag, flush=True)
        m = train_mode(method, 160.0 if method == METHODS[1] else None, seed, steps=3000)
        p = OUT / (tag + ".pt")
        torch.save(m.state_dict(), p)
    info = dict(method=method, seed=seed, threads=1, steps=3000, path=p.relative_to(ROOT).as_posix(),
                sha256=digest(p), torch=torch.__version__)
    meta.write_text(json.dumps(info, indent=2))
    print("Verified", tag, flush=True)
    return info


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m,s) for m in reversed(METHODS) for s in SEEDS]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(prepare, jobs))
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=2))
