"""Run one atomic matched fork per seed, length, condition and arm."""
from concurrent.futures import ProcessPoolExecutor
import time
import torch
from error_recovery import ARMS,JOBS,HASH,OUT,inputs,path_for,load,clip,save,check,radial_containment,sha

def dest(path,c,arm):
    return OUT/f'{path.stem}_{c}_{arm}.pt'

def score(ok):
    # First correct run starts at index 0..120. -1 is right censored.
    runs=ok[:,:128].unfold(1,8,1).all(-1)
    first=runs.long().argmax(1)
    nxt=ok.gather(1,first[:,None]+8+torch.arange(128))
    hit=runs.any(1)
    return torch.where(hit,first+1,-1),hit & (~nxt).unfold(1,8,1).all(-1).any(1)

@torch.no_grad()
def fork(job,combo=None):
    info,n,c,arm=job
    torch.set_num_threads(1)
    path=path_for(info,n)
    d=dest(path,c,arm)
    digest=sha(path)
    if d.exists():
        prior=torch.load(d,weights_only=True)
        assert prior['digest']==digest and prior.get('combo')==combo
        return
    data=torch.load(path,weights_only=True)
    assert data['protocol']==HASH and data['info']==info and data['n']==n
    m=load(info)
    i,xy=inputs(m,n)
    ids=data['ids']
    x,y=[v[ids] for v in xy[c]]
    suffix=torch.arange(n)>=i[ids,None]
    h=data['h'].clone()
    assert torch.equal(h,data['h'])
    def read():
        return m.head(m.cn(h)).argmax(-1)
    pre=read()
    assert ((pre!=xy[0][1][ids])&suffix).any(1).all()
    safe=(pre==y)&~suffix
    damage=torch.zeros_like(safe)
    if arm=='oracle_rescale':
        h=h*.25
    if combo:
        assert arm not in ARMS
        h=h*combo[0]
    trace=[]
    acc=[]
    for k in range(1,257):
        u=m.core(h,x)
        h=h+(radial_containment(u,h,x,80) if arm=='lenz80' else u)
        if arm.startswith('cap'):
            h=clip(h,int(arm[3:]))
        if combo:
            h=clip(h,combo[1])
        hit=read()==y
        acc.append((hit|~suffix).all(1))
        if k<=128:
            damage |= safe&~hit
        if k%8==0:
            z=h.norm(dim=-1)
            trace.append(torch.stack((z.mean(1),z.quantile(.9,dim=1)),1))
    norm=torch.stack(trace,1)
    assert torch.isfinite(norm).all()
    ok=torch.stack(acc,1)
    onset,again=score(ok)
    save(dict(digest=digest,arm=arm,condition=c,combo=combo,onset=onset,again=again,ok=ok,
              norm=norm,initial=((pre==y)|~suffix).all(1),safe=safe.sum(1),
              damage=damage.sum(1),minimum=(n-1-i[ids])*c),d)
    print(d.stem,len(ids),'done',flush=True)

if __name__=='__main__':
    check()
    pending=list(JOBS)
    with ProcessPoolExecutor(6) as pool:
        futures=[]
        while pending:
            for job in pending.copy():
                if path_for(*job).exists():
                    pending.remove(job)
                    futures.extend(pool.submit(fork,(*job,c,a)) for a in ARMS for c in (0,1))
            for f in futures:
                if f.done():
                    f.result()
            if pending:
                time.sleep(5)
        for f in futures:
            f.result()
    import error_recovery_report
    error_recovery_report.report()
