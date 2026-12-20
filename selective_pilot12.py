"""Exploratory in-distribution check after Phase B. No Halt or inference noise."""
import json
from concurrent.futures import ProcessPoolExecutor
import torch
from selective_train import ROOT, digest
from run_v3 import Model

@torch.no_grad()
def check(row):
    torch.set_num_threads(1)
    path = ROOT / row['path']
    assert digest(path)==row['sha256']
    m = Model('baseline',None)
    m.load_state_dict(torch.load(path,weights_only=True))
    m.eval()
    torch.manual_seed(2026)
    bits = torch.randint(2,(512,12))
    p = torch.randint(4,8,(512,))
    other = bits.clone()
    other[torch.arange(512),p] ^= 1
    a,b = [m.pre(m.emb(u)) for u in (bits,other)]
    y,z = [u.cumsum(1)%2 for u in (bits,other)]
    def roll(h,x,k):
        for _ in range(k):
            h = h+m.core(h,x)
        return h
    def ok(h,v):
        return (m.head(m.cn(h)).argmax(-1)==v).all(1)
    r = dict(method=row['method'],seed=row['seed'])
    for t,k in [(14,8),(32,64)]:
        h = roll(a,a,t)
        old = ok(h,y)
        paired = old & ok(roll(b,b,t+k),z)
        new = ok(roll(h,b,k),z)
        keep = ok(roll(h,a,k),y)
        r[str(t)] = dict(old=int(old.sum()),new=int(new.sum()),keep=int(keep.sum()),
                         paired=int(paired.sum()),strict=int((paired&new&keep).sum()),eligible=int((paired&keep).sum()))
    return r

if __name__=='__main__':
    paths = list((ROOT/'v3_ckpts/selective_a').glob('jepa_fp_noisy_??.json')) + list((ROOT/'v3_ckpts/selective_a').glob('jepa_fp_noisy_???.json'))
    paths += [p for p in (ROOT/'v3_ckpts/selective_b').glob('*.json') if not p.name.endswith('_512.json')]
    assert len(paths)==12
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(check,[json.loads(p.read_text()) for p in paths]))
    (ROOT/'results_selective_pilot12.json').write_text(json.dumps(rows,indent=2))
