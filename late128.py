"""Paired T=128 interventions, fixed horizon 172, no training."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, hashlib
import torch
from run_v3 import Model, radial_containment

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'v3_ckpts/late128'
JOBS=json.loads((ROOT/'v3_ckpts/time_only/manifest.json').read_text())
B,N=512,12


@torch.no_grad()
def run(info):
    torch.set_num_threads(1)
    path=ROOT/info['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
    dest=OUT/(path.stem+'.json')
    if dest.exists():
        return json.loads(dest.read_text())
    m=Model('baseline',None)
    m.load_state_dict(torch.load(path,weights_only=True))
    m.eval()
    torch.manual_seed(2026)
    a=torch.randint(2,(B,N))
    i=torch.randint(4,N-4,(B,))
    b=a.clone()
    b[torch.arange(B),i]^=1
    suffix=torch.arange(N)[None,:]>=i[:,None]
    ya,yb=a.cumsum(1)%2,b.cumsum(1)%2
    xa,xb=m.pre(m.emb(a)),m.pre(m.emb(b))
    def read(h):
        return m.head(m.cn(h)).argmax(-1)
    def step(h,x,r):
        u=m.core(h,x)
        return h+(radial_containment(u,h,x,r) if r else u)
    def norm(h):
        return h.norm(dim=-1,keepdim=True)
    result={}
    def branch(tag,h,r=None,gain=1,renorm=False):
        old=(read(h)==ya).all(1)
        start=h*scale32/norm(h).clamp_min(1e-6) if renorm else h
        hook=m.core.inj.register_forward_hook(lambda module,args,out:out*gain) if gain!=1 else None
        try:
            hs=hn=start
            stable=torch.ones(B,dtype=torch.bool)
            for k in range(44):
                hs=step(hs,xb,r)
                hn=step(hn,xa,r)
                if k>=36:
                    hit=read(hs)==yb
                    stable &= (hit|~suffix).all(1)
        finally:
            if hook:
                hook.remove()
        stable &= hit.all(1)
        held=(read(hn)==ya).all(1)
        joint=old&held&stable
        common=old&original
        result[tag]=dict(old=int(old.sum()),held=int(held.sum()),stable=int(stable.sum()),
            joint=int(joint.sum()),common=int(common.sum()),common_joint=int((common&joint).sum()),
            common_base=int((common&base_joint).sum()) if tag!='raw' else int(joint.sum()),
            norm128=float(norm(h).mean()),norm_start=float(norm(start).mean()),
            norm_end=float(norm(hs).mean()),norm32=float(scale32.mean()))
        return joint
    for r in [None,160,80,320]:
        h=xa
        for t in range(1,129):
            h=step(h,xa,r)
            if t==32:
                scale32=norm(h)
        if r is None:
            original=(read(h)==ya).all(1)
            base_joint=branch('raw',h)
            branch('late160',h,160)
            branch('gain2',h,gain=2)
            branch('gain4',h,gain=4)
            branch('norm32',h,renorm=True)
        else:
            branch(f'full{r}',h,r)
            if r==160:
                branch('pre160',h)
    row=dict(model=info,stats=result)
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,indent=2))
    tmp.replace(dest)
    print(path.stem,{k:v['stable'] for k,v in result.items()},flush=True)
    return row


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    assert len(JOBS)==40
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(run,JOBS))
    (ROOT/'results_late128.json').write_text(json.dumps(rows,indent=2))
