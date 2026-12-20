"""Phase B: gated migration curriculum. Checkpoint every 100 steps."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from run_v3 import Model, make_batch, set_seed, BATCH, N_TRAIN
from selective_train import ROOT, SEEDS, digest
from selective_diagnostics import diagnostics

OUT = ROOT / 'v3_ckpts/selective_b'
MODES = ('hold_plus_migration', 'migration_only', 'ce_migration')


def gate():
    a = json.loads((ROOT/'results_selective_a.json').read_text())
    rows = {r['model']['seed']:r['24'] for r in a if r['model']['method']=='jepa_fp_noisy' and not r['halt']}
    return (set(rows)==set(SEEDS) and all(r['switch']<.90 or r['latency']['median']>8 for r in rows.values())
            and 2*sum(r['paired_success'] for r in rows.values()) < sum(r['paired'] for r in rows.values()))


def objective(m, mode, i):
    bits,y = make_batch(BATCH,N_TRAIN)
    t = np.random.randint(12,17)
    pos = torch.randint(4,N_TRAIN-4,(BATCH,))
    changed = bits.clone()
    changed[torch.arange(BATCH),pos] ^= 1
    duration = torch.tensor([4,8,8])[torch.randint(3,(BATCH,))]
    if i < 1500:
        duration.fill_(8)
    split = BATCH//2 if mode=='hold_plus_migration' else 0
    duration[:split] = 0
    target = torch.where((duration==8)[:,None], changed.cumsum(1)%2, y)
    x = m.pre(m.emb(bits))
    alt = m.pre(m.emb(changed))
    h = x
    for _ in range(t):
        h = h+m.core(h,x)
    z = m.cn(h)
    hold = []
    travel = []
    for j in range(8):
        anchor = torch.where((duration>j)[:,None,None],alt,x)
        h = h+(m.core(h,anchor)+.5*torch.randn_like(h))
        if j < 4 and split:
            hold.append(F.mse_loss(m.cn(h[:split]),z[:split].detach()))
        if j >= 4:
            travel.append(m.cn(h[split:]))
    loss = F.cross_entropy(m.head(travel[-1]).flatten(0,1),target[split:].flatten())
    if mode != 'ce_migration':
        loss = loss + .5*sum(F.mse_loss(v,travel[-1].detach()) for v in travel)/4
    if split:
        keep = F.cross_entropy(m.head(z[:split]).flatten(0,1),y[:split].flatten()) + .5*sum(hold)/4
        loss = (loss+keep)/2
    return loss


def train(job):
    mode,seed = job
    torch.set_num_threads(1)
    tag = f'{mode}_{seed}'
    path = OUT/(tag+'.pt')
    resume = path.with_suffix('.resume')
    meta = path.with_suffix('.json')
    if meta.exists() and digest(path)==json.loads(meta.read_text())['sha256']:
        return
    set_seed(seed)
    m = Model('baseline',None)
    opt = torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,3000,eta_min=.0002)
    start = 0
    if resume.exists():
        obj = torch.load(resume,weights_only=True)
        m.load_state_dict(obj['model'])
        opt.load_state_dict(obj['opt'])
        sched.load_state_dict(obj['sched'])
        torch.set_rng_state(obj['rng'])
        np.random.set_state(tuple(obj['np']))
        start = obj['step']
    for i in range(start,3000):
        opt.zero_grad()
        loss = objective(m,mode,i)
        if not torch.isfinite(loss):
            raise ValueError(tag)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        sched.step()
        if (i+1)%100==0 or i==9:
            state = list(np.random.get_state())
            state[1] = state[1].tolist()
            tmp = path.with_suffix('.tmp')
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                            step=i+1,np=state,rng=torch.get_rng_state()),tmp)
            tmp.replace(resume)
            print(tag,i+1,loss.item(),flush=True)
    torch.save(m.state_dict(),path)
    meta.write_text(json.dumps(dict(seed=seed,method=mode,threads=1,steps=3000,
        torch=torch.__version__,sha256=digest(path),path=path.relative_to(ROOT).as_posix()),indent=2))


@torch.no_grad()
def test(job):
    mode,seed = job
    torch.set_num_threads(1)
    tag = f'{mode}_{seed}'
    meta = json.loads((OUT/(tag+'.json')).read_text())
    path = ROOT/meta['path']
    assert digest(path)==meta['sha256']
    m = Model('baseline',None)
    m.load_state_dict(torch.load(path,weights_only=True))
    m.eval()
    rows = []
    for halt in (False,True):
        dest = OUT/f'{tag}_{halt}_512.json'
        if not dest.exists():
            r = dict(model=meta,halt=halt)
            for n in (24,32):
                r[str(n)] = diagnostics(m,False,halt,n,512)
            dest.write_text(json.dumps(r,indent=2))
        rows.append(json.loads(dest.read_text()))
    return rows


if __name__=='__main__':
    if '--smoke' in sys.argv:
        torch.set_num_threads(1)
        for mode in MODES:
            m = Model('baseline',None)
            for i in (0,1500):
                loss = objective(m,mode,i)
                loss.backward()
                print(mode,i,loss.item())
        sys.exit()
    if not gate():
        sys.exit('Phase B gate closed')
    OUT.mkdir(exist_ok=True)
    jobs = [(m,s) for s in SEEDS for m in MODES]
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(train,jobs))
        rows = [r for pair in pool.map(test,jobs) for r in pair]
    (ROOT/'results_selective_b.json').write_text(json.dumps(rows,indent=2))
