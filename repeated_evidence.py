"""Repeated streaming evidence, no state reset. Re-run to resume completed jobs."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import torch
from continuous_scale import ROOT, PRIMARY, load, clip, sha

HASH='5a90fb91cdea6eb4dd795037963555679d45b012f993e24e70a7c3f3f76fcb7f'
OUT=ROOT/'v3_ckpts/repeated'
MODELS=json.loads((ROOT/'v3_ckpts/cap_schedule/manifest.json').read_text())+PRIMARY
JOBS=[(m,n,True) for n in (12,24) for mode in ('soft56','delayed56','randomized_time_only')
      for m in MODELS if m['method']==mode]+[(m,12,False) for m in MODELS if m['method']=='soft56']
B=512

def schedule(n):
    g=torch.Generator().manual_seed(20261221+n)
    a=torch.randint(2,(B,n),generator=g)
    scores=torch.rand(21,3,B,generator=g)
    flip=(scores.argmin(1)[:,None,:]!=torch.arange(3)[None,:,None]).reshape(63,B)
    off=torch.randint(21,(63,B),generator=g)
    pos=torch.randint(4,n-4,(63,B),generator=g)
    assert (flip[:15].sum(0)==10).all() and (flip.sum(0)==42).all()
    return a,flip,off,pos

def totals(records):
    s={k:sum(r[k] for r in records) for k in records[0]}
    def ratio(a,b):
        return s[a]/s[b] if s[b] else None
    return dict(pre=s['pre']/(B*len(records)),switch=ratio('stable','flips'),
                joint=ratio('joint','flips'),hold=ratio('held','holds'),
                conditional_hold=ratio('held','hold_pre'),damage=ratio('damaged','safe'))

@torch.no_grad()
def run(job, trace=None):
    torch.set_num_threads(1)
    info,n,capped=job
    name=info['method'] if capped else 'soft56_uncapped'
    tag=f"{name}_{info['seed']}_n{n}"
    dest=OUT/(tag+'.json')
    model=load(info)
    if trace is None and dest.exists():
        result=json.loads(dest.read_text())
        assert result['protocol']==HASH and result['model']==info
        return result
    a,flips,offsets,positions=schedule(n)
    def encode(bits):
        return model.pre(model.emb(bits))
    def step(h,x,y):
        h=h+model.core(h,x)
        if capped:
            h=clip(h,56)
        return h,model.head(model.cn(h)).argmax(-1)==y
    x=encode(a)
    h=x
    y=a.cumsum(1)%2
    perfect=torch.ones(B,dtype=torch.bool)
    events=perfect.clone()
    for k in range(64):
        h,ok=step(h,x,y)
        if trace is not None:
            trace.append(ok.all(1))
        if k>=56:
            perfect &= ok.all(1)
    result=dict(protocol=HASH,model=info,arm=name,n=n,warmup=int(perfect.sum()),slots=[])
    for j,(flip,offset,pos) in enumerate(zip(flips,offsets,positions),1):
        b=a.clone()
        b[torch.arange(B),pos]^=flip.long()
        xb=encode(b)
        yb=b.cumsum(1)%2
        prefix=torch.arange(n)[None,:]<pos[:,None]
        assert torch.equal(y!=yb,flip[:,None]&~prefix)
        pre=torch.zeros_like(ok)
        final=torch.zeros_like(ok)
        stable=torch.ones_like(flip)
        retained=stable.clone()
        for k in range(1,65):
            t=k-offset
            pre=torch.where((t==1)[:,None],ok,pre)
            if k<=20:
                now=(t>0)[:,None]
                h,ok=step(h,torch.where(now[:,:,None],xb,x),torch.where(now,yb,y))
            else:
                h,ok=step(h,xb,yb)
            final=torch.where((t==44)[:,None],ok,final)
            correct=ok.all(1)
            if trace is not None:
                trace.append(correct)
            stable &= correct | (t<37) | (t>44)
            retained &= correct | (t<1) | (t>44)
            perfect &= correct | (flip & (t>=1) & (t<=36))
        a,x,y=b,xb,yb
        old=pre.all(1)
        joint=flip & old & stable
        held=~flip & old & retained
        events &= joint|held
        perfect &= events
        safe=prefix & pre & flip[:,None]
        result['slots'].append(dict(pre=int(old.sum()),flips=int(flip.sum()),holds=int((~flip).sum()),
            stable=int((stable&flip).sum()),joint=int(joint.sum()),held=int(held.sum()),
            hold_pre=int((old&~flip).sum()),safe=int(safe.sum()),damaged=int((safe&~final).sum())))
        if j in (15,63):
            assert torch.isfinite(h).all()
            score=totals(result['slots'])
            score.update(complete=float(perfect.float().mean()),failure=float((~events).float().mean()),
                         endpoint=float(ok.all(1).float().mean()))
            result[str(64*(j+1))]=score
            print(tag,64*(j+1),score['joint'],score['complete'],flush=True)
            if j==15 and trace is None:
                (OUT/(tag+'.early')).write_text(json.dumps(result))
    result['last15']=totals(result['slots'][-15:])
    if trace is not None:
        return result
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result))
    tmp.replace(dest)
    return result

if __name__=='__main__':
    assert sha(ROOT/'PREREG_repeated_evidence.md')==HASH
    assert len(JOBS)==70
    OUT.mkdir(exist_ok=True)
    if '--check' in sys.argv:
        for info in MODELS:
            assert sha(ROOT/info['path'])==info['sha256']
        for n in (12,24):
            schedule(n)
        print('Protocol, 30 model hashes and schedules verified',flush=True)
    else:
        with ProcessPoolExecutor(7) as pool:
            rows=list(pool.map(run,JOBS))
        (ROOT/'results_repeated_evidence.json').write_text(json.dumps(rows))
