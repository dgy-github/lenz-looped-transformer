from recovery2048 import ROOT,JOBS,check,load,sha,path,clip,save,score,torch,ProcessPoolExecutor,bits_equal
from recovery2048_run import read,armfile
H='0e0606876fb4d39383487fd606fc13c0eef4c1319b8707465669592b3a79898a'
OUT=ROOT/'v3_ckpts/subspace_forks'
ARMS=['full','decision','complement','reset']
def target(job,c,a):
    return OUT/f'{path(job).stem}_{c}_{a}.pt'

@torch.no_grad()
def run(task):
    job,c,a=task
    torch.set_num_threads(1)
    dest=target(job,c,a)
    digest=sha(path(job))
    if dest.exists():
        old=read(dest)
        assert old['protocol']==H and old['digest']==digest
        return
    d=read(path(job))
    assert d['info']==job[1]
    m=load(job[1])
    B=torch.linalg.svd(m.head.weight,full_matrices=False).Vh
    torch.testing.assert_close(B@B.T,torch.eye(2),atol=1e-6,rtol=1e-6)
    ids=(~d['exclude']).nonzero().flatten() if c else torch.arange(len(d['idx']))
    parts=[]
    for idx in ids.split(256):
        x=m.pre(m.emb(d['b' if c else 'a'][idx]))
        y=d['yb' if c else 'y'][idx]
        h=d['h'][idx].clone()
        assert bits_equal(h,d['h'][idx])
        suffix=torch.arange(job[0])>=d['i'][idx,None]
        def hit():
            return m.head(m.cn(h)).argmax(-1)==y
        pre=hit()
        safe=pre&~suffix
        assert not (pre|~suffix).all(1).any()
        p=(h@B.T)@B
        q=h-p
        assert (q@B.T).abs().max()<1e-4
        v={'full':h/8,'decision':h-.875*p,'complement':p+q/8,'reset':x}[a]
        assert torch.allclose(p/8+q,h-.875*p,atol=1e-5)
        if a=='reset':
            assert bits_equal(v,x)
        before=h
        h=clip(v,56)
        delta=(h-before).norm(dim=-1).mean(1)
        immediate=(hit()&safe).sum(1)
        intact=safe.clone()
        tape=[]
        for k in range(1,257):
            h=clip(h+m.core(h,x),56)
            ok=hit()
            tape.append((ok|~suffix).all(1))
            if k<=128:
                intact &= ok
            if k==128:
                final=(ok&safe).sum(1)
        assert torch.isfinite(h).all()
        tape=torch.stack(tape,1)
        onset,again=score(tape)
        parts.append(dict(idx=idx,safe=safe.sum(1),immediate=immediate,final=final,
                      intact=intact.sum(1),onset=onset,again=again,delta=delta,ok=tape))
    row={k:torch.cat([r[k] for r in parts]) for k in parts[0]}
    save(dict(**row,digest=digest,protocol=H,arm=a,c=c),dest)
    print(dest.stem,len(ids),flush=True)

if __name__=='__main__':
    check()
    assert sha(ROOT/'PREREG_subspace_forks.md')==H
    OUT.mkdir(exist_ok=True)
    for job in JOBS:
        for c in (0,1):
            assert read(armfile(job,c,'cap56'))['digest']==sha(path(job))
    print('All pool hashes verified',flush=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,[(j,c,a) for c in (0,1) for j in JOBS for a in ARMS]))
    from subspace_report import report
    report()
