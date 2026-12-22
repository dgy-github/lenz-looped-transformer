"""Revised error recovery experiment, separate from the 512-pool pilot."""
import json, torch, sys, math
from concurrent.futures import ProcessPoolExecutor
from continuous_scale import ROOT,PRIMARY,sha,load,clip
from run_v3 import radial_containment
from error_forks import score
from error_recovery import save

OUT=ROOT/'v3_ckpts/recovery2048'
P='5f9665978640e747ad8274eb5835587e55fa76936d68f68b7d01540a8dcd51f5'
S='f24b06b4bfd6f12f3acd0f2344f065d938077ca2b5c5bae0d3aa99c63a6a8828'
JOBS=[(n,info) for n in (12,24) for info in PRIMARY]
ARMS=['none','cap40','cap56','cap80','cap112','lenz80','oracle_rescale']
MECH=['scramble_cap56','shuffle_cap56','reset_cap56']
def check():
    OUT.mkdir(exist_ok=True)
    for name,h in [('PREREG_error_recovery',P),('SUPPLEMENT_error_recovery_2048',S)]:
        assert sha(ROOT/(name+'.md'))==h==(ROOT/(name+'.sha256')).read_text().split()[0]
    assert len(PRIMARY)==10
    for info in PRIMARY:
        assert sha(ROOT/info['path'])==info['sha256']

def path(job):
    n,info=job
    return OUT/f"{n}_{info['seed']}.pt"

def scramble(h,seed):
    g=torch.Generator().manual_seed(seed)
    q,r=torch.linalg.qr(torch.randn(*h.shape,h.size(-1),generator=g))
    q=q*r.diagonal(dim1=-2,dim2=-1).sign().unsqueeze(-2)
    z=(q@h.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(z.norm(dim=-1),h.norm(dim=-1),atol=1e-5,rtol=2e-6)
    return z

def change(h,x,arm,seed):
    if arm=='scramble_cap56':
        return torch.stack([scramble(v,int(k)) for v,k in zip(h,seed)])
    if arm=='shuffle_cap56':
        return torch.stack([v[torch.randperm(len(v),generator=torch.Generator().manual_seed(int(k)))] for v,k in zip(h,seed)])
    if arm=='reset_cap56':
        return x.clone()
    if arm=='oracle_rescale':
        return h*.25
    if arm.startswith('cap'):
        return clip(h,int(arm[3:]))
    return h

def bits_equal(a,b):
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

@torch.no_grad()
def gate():
    check()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    for n in (12,24):
        m=load(PRIMARY[0])
        a=torch.randint(2,(1,n))
        x=m.pre(m.emb(a))
        h=x
        for _ in range(64):
            h=clip(h+m.core(h,x),56)
        file=OUT/f'gate{n}.pt'
        save(dict(h=h,x=x,a=a,step=64,capture_masks=None),file)
        state=torch.load(file,weights_only=True)
        v=state['h']
        for arm in ARMS+MECH:
            assert bits_equal(v.clone(),h)
        z=change(v,x,'scramble_cap56',[123])
        assert bits_equal(z,change(v,x,'scramble_cap56',[123]))
        assert not bits_equal(z,v)
        assert bits_equal(change(v,x,'reset_cap56',None),x)
        for k in range(1,34):
            h=clip(h+m.core(h,x),56)
            v=clip(v+m.core(v,state['x']),56)
            state['step']+=1
            assert bits_equal(h,v) and state['step']==64+k
        print('PASS',n,'resume +1/+32/+33, rotation, reset',flush=True)
    (OUT/'gate.json').write_text(json.dumps(dict(protocol=P,supplement=S,passed=True,steps=[1,32,33],rotation=True,reset=True)))

def pool(n):
    torch.manual_seed(2026)
    ids=torch.randperm(1<<n)[:2048].clone()
    a=(ids[:,None]>>torch.arange(n))&1
    i=torch.randint(4,n-4,(2048,))
    b=a.clone()
    b[torch.arange(len(a)),i]^=1
    return a,b,i

@torch.no_grad()
def collect(job):
    torch.set_num_threads(1)
    n,info=job
    dest=path(job)
    if dest.exists():
        assert torch.load(dest,weights_only=True)['protocol']==(P,S)
        return
    m=load(info)
    a,b,i=pool(n)
    x=m.pre(m.emb(a))
    y=a.cumsum(1)%2
    suffix=torch.arange(n)>=i[:,None]
    used=torch.zeros(len(a),dtype=torch.bool)
    rows=[]
    def add(ids,h,src,t,sigma=0):
        if len(ids):
            rows.append((ids,h.clone(),torch.full_like(ids,src),torch.full_like(ids,t),torch.full_like(ids,sigma)))
    visited=[]
    for cap in (56,80,112):
        if used.sum()>=200:
            break
        visited.append(cap)
        for ids in (~used).nonzero().flatten().split(256):
            xx=x[ids]
            yy=y[ids]
            ss=suffix[ids]
            h=xx
            ever=torch.zeros(len(ids),dtype=torch.bool)
            good=bad=whole=torch.zeros(len(ids),dtype=torch.long)
            for t in range(1,513):
                h=clip(h+m.core(h,xx),cap)
                if t!=128 and t!=256 and t!=512 and used[ids].all():
                    break
                hit=m.head(m.cn(h)).argmax(-1)==yy
                ok=(hit|~ss).all(1)
                whole=(whole+1)*hit.all(1)
                good=(good+1)*ok
                bad=(bad+1)*~ok
                ever |= good>=8
                if t in (128,256,512):
                    take=ever & (bad>=8) & ~used[ids]
                    add(ids[take],h[take],cap,t)
                    used[ids[take]]=True
                if cap==56 and t==128 and ids[0]<512:
                    available=whole>=8
                    for s in (5,10,15):
                        noise=torch.nn.functional.normalize(torch.randn_like(h),dim=-1)*h.norm(dim=-1,keepdim=True)*(s/10)
                        torch.testing.assert_close(noise.norm(dim=-1),h.norm(dim=-1)*(s/10),rtol=2e-6,atol=1e-5)
                        v=h+noise
                        take=available.clone()
                        for _ in range(8):
                            v=clip(v+m.core(v,xx),56)
                            take &= ((m.head(m.cn(v)).argmax(-1)!=yy)&ss).any(1)
                        add(ids[take],v[take],0,136,s)
                        available &= ~take
        print(dest.stem,cap,int(used.sum()),flush=True)
    idx,h,src,t,sigma=map(torch.cat,zip(*rows))
    assert torch.isfinite(h).all()
    assert (idx+(src==0)*2048).unique().numel()==len(idx)
    ans=b.cumsum(1)%2
    pred=m.head(m.cn(h)).argmax(-1)
    assert ((pred!=y[idx])&suffix[idx]).any(1).all()
    exclude=((pred==ans[idx])|~suffix[idx]).all(1)
    save(dict(protocol=(P,S),info=info,n=n,idx=idx,h=h,src=src,step=t,capture_masks=None,
              sigma10=sigma,a=a[idx],b=b[idx],y=y[idx],yb=ans[idx],i=i[idx],
              exclude=exclude,visited=visited,rotation_seed=idx+(src==0)*2048+n*10000+info['seed']*1000000),dest)
    print('saved',dest.stem,len(idx),flush=True)

if __name__=='__main__':
    gate()
    if '--collect' in sys.argv:
        with ProcessPoolExecutor(6) as executor:
            list(executor.map(collect,JOBS))
