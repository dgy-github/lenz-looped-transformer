"""Exploratory fixed rescaling after the initial norm32 observation."""
from late128 import ROOT, JOBS, Model, B,N, torch, json, hashlib, ProcessPoolExecutor

@torch.no_grad()
def run(info):
    torch.set_num_threads(1)
    path=ROOT/info['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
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
    h=xa
    for _ in range(128):
        h=h+m.core(h,xa)
    old=(read(h)==ya).all(1)
    out=dict(seed=info['seed'])
    for scale in (.25,.5):
        v=w=h*scale
        stable=torch.ones(B,dtype=torch.bool)
        for t in range(44):
            v=v+m.core(v,xb)
            w=w+m.core(w,xa)
            if t>=36:
                hit=read(v)==yb
                stable &= (hit|~suffix).all(1)
        stable &= hit.all(1)
        held=(read(w)==ya).all(1)
        out[str(scale)] = dict(stable=int(stable.sum()),held=int(held.sum()),joint=int((old&stable&held).sum()))
    return out

if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(run,[r for r in JOBS if r['method']=='randomized_time_only']))
    (ROOT/'late128_scale.json').write_text(json.dumps(rows,indent=2))
