"""Frozen six-arm randomized migration experiment. Re-run to resume."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from run_v3 import Model, set_seed, BATCH
from selective_train import ROOT, SEEDS, digest

OUT = ROOT / 'v3_ckpts/randomized'
MODES = ('randomized_migration','ce_randomized_migration','randomized_length_only',
         'randomized_time_only','fixed_schedule_migration','jepa_fp_noisy')
PROTOCOL = 'dedaeb41f4f1e38cd87f93aee2b192d40e2a55b42d418bec8362a0e8fc6a1e59'


def verify():
    if digest(ROOT/'PREREG_randomized_migration.md') != PROTOCOL:
        raise RuntimeError('Protocol mismatch')


def schedule(seed, mode):
    rng = np.random.default_rng(seed+519)
    migrate = rng.permutation(3000) < 1500
    lengths = rng.choice([12,16,20,24],3000)
    times = rng.choice([8,12,16,20,24,28,36,44],3000)
    hold = rng.integers(12,17,3000)
    for i in range(3000):
        change = bool(migrate[i] and mode != MODES[5])
        n = int(lengths[i]) if mode in MODES[:3] else 12
        t = int(times[i]) if mode in (MODES[0],MODES[1],MODES[3]) else 14
        yield n,t if change else int(hold[i]),change


def objective(m, mode, plan, seed, i):
    n,t,change = plan
    torch.manual_seed(seed*10000+i)
    bits = torch.randint(2,(BATCH,n))
    x = m.pre(m.emb(bits))
    h = x
    for _ in range(t):
        h = h+m.core(h,x)
    ce_only = mode==MODES[1]
    if change:
        pos = torch.randint(4,n-4,(BATCH,))
        other = bits.clone()
        other[torch.arange(BATCH),pos] ^= 1
        alt = m.pre(m.emb(other))
        dur = torch.tensor([2,4,8,24,24])[torch.randint(5,(BATCH,))]
        target = torch.where((dur==24)[:,None],other,bits)
        states = []
        for j in range(24):
            anchor = torch.where((dur>j)[:,None,None],alt,x)
            h = h+(m.core(h,anchor)+.5*torch.randn_like(h))
            if j>=20:
                states.append(m.cn(h))
        z = states[-1]
    else:
        z = m.cn(h)
        target = bits
        states = []
        for _ in range(4):
            h = h+(m.core(h,x)+.5*torch.randn_like(h))
            states.append(m.cn(h))
    loss = F.cross_entropy(m.head(z).flatten(0,1),(target.cumsum(1)%2).flatten())
    if not ce_only:
        loss = loss+.5*sum(F.mse_loss(v,z.detach()) for v in states)/4
    return loss


def train(job):
    verify()
    mode,seed = job
    torch.set_num_threads(1)
    tag = f'{mode}_{seed}'
    path = OUT/(tag+'.pt')
    resume = path.with_suffix('.resume')
    meta = path.with_suffix('.json')
    if meta.exists():
        info = json.loads(meta.read_text())
        assert info['protocol']==PROTOCOL and digest(path)==info['sha256']
        return info
    set_seed(seed)
    m = Model('baseline',None)
    opt = torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,3000,eta_min=.0002)
    start = tokens = 0
    if resume.exists():
        state = torch.load(resume,weights_only=True)
        assert state['protocol']==PROTOCOL
        m.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['sched'])
        start,tokens = state['step'],state['tokens']
    for i,plan in enumerate(schedule(seed,mode)):
        if i<start:
            continue
        opt.zero_grad()
        loss = objective(m,mode,plan,seed,i)
        if not torch.isfinite(loss):
            raise ValueError(tag)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        sched.step()
        n,t,change = plan
        tokens += BATCH*n*(t+(24 if change else 4))
        if (i+1)%100==0 or i==9:
            tmp = path.with_suffix('.tmp')
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                            step=i+1,tokens=tokens,protocol=PROTOCOL),tmp)
            tmp.replace(resume)
            print(tag,i+1,loss.item(),flush=True)
    torch.save(m.state_dict(),path)
    info = dict(seed=seed,method=mode,threads=1,steps=3000,token_steps=tokens,
                torch=torch.__version__,protocol=PROTOCOL,sha256=digest(path),path=path.relative_to(ROOT).as_posix())
    meta.write_text(json.dumps(info,indent=2))
    return info


if __name__=='__main__':
    verify()
    OUT.mkdir(parents=True,exist_ok=True)
    if '--smoke' in sys.argv:
        torch.set_num_threads(1)
        for mode in MODES:
            plans = list(schedule(42,mode))
            assert sum(p[2] for p in plans)==(0 if mode==MODES[5] else 1500)
            for change in {p[2] for p in plans}:
                plan = max(p for p in plans if p[2]==change)
                loss = objective(Model('baseline',None),mode,plan,42,0)
                loss.backward()
                assert torch.isfinite(loss)
                print(mode,plan,flush=True)
    else:
        with ProcessPoolExecutor(9) as pool:
            rows = list(pool.map(train,[(m,s) for m in MODES for s in SEEDS]))
        (OUT/'manifest.json').write_text(json.dumps(rows,indent=2))
