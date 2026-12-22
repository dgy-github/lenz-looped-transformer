"""Matched ten-arm runner. Mechanism files contain only E1-selected strata."""
import torch, json, time, os
from concurrent.futures import ProcessPoolExecutor
from recovery2048 import (OUT,P,S,JOBS,ARMS,MECH,check,path,load,clip,score,sha,save,
                          bits_equal,change,radial_containment)

def armfile(job,c,arm):
    return OUT/f'{path(job).stem}_{c}_{arm}.pt'

def read(p):
    return torch.load(p,weights_only=True)

def source_ids(d,c,sources):
    use=torch.isin(d['src'],torch.tensor(sources))
    if c:
        use &= ~d['exclude']
    return use.nonzero().flatten()

@torch.no_grad()
def batch(m,d,idx,c,arm):
    n=d['n']
    x=m.pre(m.emb(d['b' if c else 'a'][idx]))
    y=d['yb' if c else 'y'][idx]
    h=d['h'][idx].clone()
    assert bits_equal(h,d['h'][idx])
    suffix=torch.arange(n)>=d['i'][idx,None]
    safe=(m.head(m.cn(h)).argmax(-1)==y)&~suffix
    assert not (((m.head(m.cn(h)).argmax(-1)==y)|~suffix).all(1)).any()
    damage=torch.zeros_like(safe)
    h=change(h,x,arm,d['rotation_seed'][idx])
    if arm=='reset_cap56':
        assert bits_equal(h,x)
    if arm=='oracle_rescale':
        assert bits_equal(h,d['h'][idx]*.25)
    radius=56 if arm in MECH else int(arm[3:]) if arm.startswith('cap') else None
    if arm in MECH:
        h=clip(h,56)
    if arm=='reset_cap56':
        confirmed=torch.zeros_like(h)
        run=torch.zeros(len(h),dtype=torch.long)
        seen=torch.zeros_like(run,dtype=torch.bool)
    norm=[]; ok=[]
    maxnorm=h.norm(dim=-1).max()
    start=h.norm(dim=-1).mean(1)
    for k in range(1,257):
        u=m.core(h,x)
        h=h+(radial_containment(u,h,x,80) if arm=='lenz80' else u)
        if radius:
            h=clip(h,radius)
            maxnorm=torch.maximum(maxnorm,h.norm(dim=-1).max())
        hit=m.head(m.cn(h)).argmax(-1)==y
        ok.append((hit|~suffix).all(1))
        if k<=128:
            damage |= safe&~hit
            if arm=='reset_cap56':
                run=(run+1)*ok[-1]
                found=(run>=8)&~seen
                confirmed[found]=h[found]
                seen |= found
        if k%8==0:
            z=h.norm(dim=-1)
            norm.append(torch.stack([z.mean(1),z.quantile(.9,dim=1)],1))
    if radius:
        assert maxnorm<=radius+1e-4
    acc=torch.stack(ok,1)
    onset,again=score(acc)
    result=dict(idx=idx,ok=acc,onset=onset,again=again,norm=torch.stack(norm,1),
                safe=safe.sum(1),damage=damage.sum(1),start=start,peak=maxnorm[None])
    assert torch.isfinite(result['norm']).all()
    if arm=='reset_cap56':
        assert torch.equal(seen,onset>0)
        result['correct']=confirmed
    return result

def execute(task):
    job,c,arm,sources=task
    torch.set_num_threads(1)
    dest=armfile(job,c,arm)
    data=read(path(job))
    assert data['protocol']==(P,S) and data['info']==job[1]
    idx=source_ids(data,c,sources)
    if not len(idx):
        return
    digest=sha(path(job))
    if dest.exists():
        old=read(dest)
        assert old['digest']==digest and old['arm']==arm and old['c']==c and torch.equal(old['idx'],idx)
        return
    m=load(job[1])
    pieces=[batch(m,data,part,c,arm) for part in idx.split(256)]
    out={key:torch.cat([part[key] for part in pieces]) for key in pieces[0]}
    save(dict(**out,digest=digest,arm=arm,c=c),dest)
    print(dest.stem,len(idx),flush=True)

def tasks(which,selected=None):
    for job in JOBS:
        for c in (0,1):
            sources=[s for s in (56,80,112,0) if selected is None or (job[0],s,c) in selected]
            if sources:
                for a in which:
                    yield job,c,a,sources

def sanity(task):
    job,c,a,sources=task
    d=read(path(job))
    idx=source_ids(d,c,sources)
    if not len(idx):
        return
    r=read(armfile(job,c,a))
    assert r['digest']==sha(path(job)) and torch.equal(idx,r['idx'])
    assert r['arm']==a and r['c']==c
    assert all(torch.equal(u,v) for u,v in zip(score(r['ok']),(r['onset'],r['again'])))
    curve=r['norm'][:,:,0].mean(0)
    start=r['start'].mean()
    if a=='none':
        assert curve[-1]>start
    if a.startswith('cap') or a in MECH:
        assert r['peak'].max() <= (56 if a in MECH else int(a[3:]))+1e-4
    if a=='oracle_rescale':
        torch.testing.assert_close(r['start'],d['h'][idx].norm(dim=-1).mean(1)*.25)
    return dict(cell=armfile(job,c,a).stem,start=float(start),end=float(curve[-1]),
                dips=int((curve[1:]<curve[:-1]).sum()),peak=float(r['peak'].max()) if a.startswith('cap') or a in MECH else None)

if __name__=='__main__':
    check()
    torch.set_num_threads(1)
    assert json.loads((OUT/'gate.json').read_text())['passed']
    while not all(path(j).exists() for j in JOBS):
        time.sleep(5)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(execute,tasks(ARMS)))
        audit=[sanity(t) for t in tasks(ARMS)]
        (OUT/'audit.json').write_text(json.dumps(audit))
        from recovery2048_report import adjudicate,deliver
        selected=adjudicate()
        print('E1 selected',sorted(selected),flush=True)
        (OUT/'selected.json').write_text(json.dumps(sorted(selected)))
        list(pool.map(execute,tasks(MECH,selected)))
        audit.extend(sanity(t) for t in tasks(MECH,selected))
        (OUT/'audit.json').write_text(json.dumps(audit))
    deliver(selected)

