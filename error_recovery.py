"""Frozen matched-state collection and inference forks."""
import torch, sys
from concurrent.futures import ProcessPoolExecutor
from continuous_scale import ROOT,PRIMARY,clip,load,sha
from run_v3 import radial_containment

HASH='7cd1e50c79487fabb68e0cbb957c83fc544b4a61a1e20523deb1c42d8fbfdbe5'
OUT=ROOT/'v3_ckpts/error_recovery'
ARMS=['cap56','none','lenz80','cap40','cap80','cap112','oracle_rescale']
JOBS=[(info,n) for n in [12,24] for info in PRIMARY]

def save(data,path):
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)

def inputs(m,n):
    torch.manual_seed(2026)
    a=torch.randint(2,(512,n))
    i=torch.randint(4,n-4,(512,))
    b=a.clone()
    b[torch.arange(512),i]^=1
    return i,[(m.pre(m.emb(v)),v.cumsum(1)%2) for v in (a,b)]

def path_for(info,n):
    return OUT/f"n{n}_{info['seed']}.pt"

@torch.no_grad()
def collect(job):
    info,n=job
    path=path_for(info,n)
    if path.exists():
        return
    torch.set_num_threads(1)
    m=load(info)
    i,((x,y),_)=inputs(m,n)
    suffix=torch.arange(n)>=i[:,None]
    used=torch.zeros(512,dtype=torch.bool)
    rows=[]
    def add(mask,h,source,t):
        ids=mask.nonzero().flatten()
        rows.append((ids,h[ids],torch.full_like(ids,source),torch.full_like(ids,t)))
        print(path.stem,source,t,len(ids),flush=True)
    for cap in [56,80,112]:
        if used.sum()>=200:
            break
        h=x
        ever=torch.zeros_like(used)
        good=bad=whole=torch.zeros(512,dtype=torch.long)
        for t in range(1,513):
            h=clip(h+m.core(h,x),cap)
            hit=m.head(m.cn(h)).argmax(-1)==y
            ok=(hit|~suffix).all(1)
            whole=(whole+1)*hit.all(1)
            good=(good+1)*ok
            bad=(bad+1)*~ok
            ever |= good>=8
            if t in (128,256,512):
                take=ever & (bad>=8) & ~used
                add(take,h,cap,t)
                used |= take
            if cap==56 and t==128:
                base=h.clone()
                valid=whole>=8
    for sigma in [0.5,1,1.5]:
        h=base+torch.randn_like(base)*base.norm(dim=-1,keepdim=True)*(sigma/base.size(-1)**0.5)
        take=valid.clone()
        for _ in range(8):
            h=clip(h+m.core(h,x),56)
            take &= ((m.head(m.cn(h)).argmax(-1)!=y)&suffix).any(1)
        add(take,h,int(sigma*10),136)
    ids,h,source,t=map(torch.cat,zip(*rows))
    assert torch.isfinite(h).all()
    save(dict(protocol=HASH,info=info,n=n,ids=ids,h=h,source=source,t=t),path)

def check():
    assert sha(ROOT/'PREREG_error_recovery.md')==HASH
    assert len(PRIMARY)==10
    for info in PRIMARY:
        assert sha(ROOT/info['path'])==info['sha256']
    OUT.mkdir(exist_ok=True)
    print('Protocol and ten checkpoints verified',flush=True)

if __name__=='__main__':
    check()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(collect,JOBS))
