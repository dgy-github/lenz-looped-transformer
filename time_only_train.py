"""Fixed-length ten-seed follow-up. Re-run to resume."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from run_v3 import Model, set_seed, BATCH
from selective_train import ROOT, SEEDS, digest

OUT = ROOT / 'v3_ckpts/time_only'
MODES = ('randomized_time_only','fixed_schedule_migration','jepa_fp_noisy','ce_randomized_time_only')
ALL = (*SEEDS,1,2,3,5,8,13,21)
PROTOCOL = 'ffef01847b9f4201e1318c870b0172468ea83c41c55c4abd7cb8be6f86ebcf85'


def verify():
    if digest(ROOT/'PREREG_randomized_time_only.md') != PROTOCOL:
        raise RuntimeError('Protocol mismatch')


def schedule(seed, mode):
    rng = np.random.default_rng(seed+519)
    migrate = rng.permutation(3000) < 1500
    lengths = rng.choice([12,16,20,24],3000)
    times = rng.choice([8,12,16,20,24,28,36,44],3000)
    hold = rng.integers(12,17,3000)
    for i in range(3000):
        change = bool(migrate[i] and mode != MODES[2])
        n = 12
        t = int(times[i]) if mode in (MODES[0],MODES[3]) else 14
        yield n,t if change else int(hold[i]),change


def objective(m, mode, plan, seed, i):
    n,t,change = plan
    torch.manual_seed(seed*10000+i)
    bits = torch.randint(2,(BATCH,n))
    x = m.pre(m.emb(bits))
    h = x
    for _ in range(t):
        h = h+m.core(h,x)
    ce_only = mode==MODES[3]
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
        print("Resuming",tag,start,flush=True)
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



def prepare(job):
    mode,seed=job
    if seed in SEEDS and mode!=MODES[3]:
        old = json.loads((ROOT/'v3_ckpts/randomized'/f'{mode}_{seed}.json').read_text())
        if digest(ROOT/old['path'])!=old['sha256']:
            raise ValueError(job)
        return old
    return train(job)


if __name__=='__main__':
    verify()
    OUT.mkdir(exist_ok=True,parents=True)
    import randomized_train as prev
    prev.verify()
    for mode in MODES:
        for seed in ALL:
            oldmode = MODES[0] if mode==MODES[3] else mode
            assert list(schedule(seed,mode))==list(prev.schedule(seed,oldmode))
    jobs=[(m,s) for m in MODES for s in ALL]
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(prepare,jobs))
    (OUT/'manifest.json').write_text(json.dumps(rows,indent=2))
