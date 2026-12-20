"""Frozen continuous control. Per-policy/seed JSONs are atomic resume points."""
import json, hashlib, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import torch
from run_v3 import Model

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'v3_ckpts/continuous'
HASH='9a0d3a020d09690a414d3f48fda4e7c04828bb3cb55620156bb1b6f13b7f7400'
JOBS=json.loads((ROOT/'v3_ckpts/time_only/manifest.json').read_text())
PRIMARY=[j for j in JOBS if j['method']=='randomized_time_only']
CAPS=['cap56','cap40','cap80','cap112']
FIRST=['raw','cap56','relative','cap40','cap80','cap112']
ORACLE=['oracle_a0.25','oracle_a0.125','oracle_a0.375','oracle_a0.5','oracle_norm56','oracle_gain2','oracle_gain4','oracle_gain8']
REST=['periodic','global','decay0.99','decay0.995']+['late'+k[3:] for k in CAPS]+ORACLE
TIMES=[128,256,512]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    assert sha(ROOT/'PREREG_continuous_scale_control.md')==HASH
    assert len(PRIMARY)==10 and len(JOBS)==40

def clip(h,r):
    return h*(r/h.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1)

def target(info,n,arm):
    return OUT/f"{info['method']}_{info['seed']}_{n}_{arm}.json"

def load(info):
    p=ROOT/info['path']
    assert sha(p)==info['sha256']
    m=Model('baseline',None)
    m.load_state_dict(torch.load(p,weights_only=True))
    return m.eval()

def stats(h):
    z=h.norm(dim=-1)
    return [float(z.mean()),float(torch.quantile(z,.9))]

@torch.no_grad()
def run(job):
    info,n,arm=job
    torch.set_num_threads(1)
    dest=target(*job)
    if dest.exists():
        row=json.loads(dest.read_text())
        assert row['protocol']==HASH and row['model']['sha256']==info['sha256']
        return
    m=load(info)
    torch.manual_seed(2026)
    a=torch.randint(2,(512,n))
    i=torch.randint(4,n-4,(512,))
    b=a.clone()
    b[torch.arange(512),i]^=1
    suffix=torch.arange(n)[None,:]>=i[:,None]
    ya,yb=a.cumsum(1)%2,b.cumsum(1)%2
    xa,xb=m.pre(m.emb(a)),m.pre(m.emb(b))
    def read(h):
        return m.head(m.cn(h)).argmax(-1)
    offset=info['method']=='randomized_time_only' and n==12 and arm in FIRST+['periodic']
    times=sorted(TIMES+([271,527] if offset else []))
    policy=arm.split('_')[0] if arm.startswith('pulse') else arm
    pulse=arm.startswith('pulse')
    if pulse:
        policy=arm.split('_')[1]
        times=[256]
    oracle=policy.startswith('oracle')
    if policy=='relative':
        den=m.core.inj(m.pre(m.emb(torch.arange(2)))).norm(dim=-1).mean()
        radii={id(x):56*m.core.inj(x).norm(dim=-1,keepdim=True)/den for x in (xa,xb)}
    # Only the scheduled controls below depend on the absolute clock.
    def update(h,x,step):
        u=m.core(h,x)
        if policy.startswith('decay'):
            return float(policy[5:])*h+u
        v=h+u
        if policy.startswith('cap'):
            return clip(v,float(policy[3:]))
        if policy=='relative':
            return clip(v,radii[id(x)])
        if policy.startswith('late') and step>=32:
            return clip(v,float(policy[4:]))
        if policy=='periodic' and step%32==0:
            return .5*v
        if policy=='global':
            return v*(56*n**.5/v.flatten(1).norm(dim=1).clamp_min(1e-8)).clamp_max(1)[:,None,None]
        return v

    row=dict(model=info,protocol=HASH,n=n,arm=arm,trace={},cells={})
    states={}
    h=xa
    for step in range(1,max(times)+45):
        h=update(h,xa,step)
        if step%16==0:
            row['trace'][step]=stats(h)
        if step in times or step-44 in times:
            states[step]=h
    for t in times:
        h=states[t]
        old=read(h)==ya
        safe=old&~suffix
        hook=None
        if policy.startswith('oracle_a'):
            h=h*float(policy[8:])
        if policy=='oracle_norm56':
            h=56*torch.nn.functional.normalize(h,dim=-1)
        if policy.startswith('oracle_gain'):
            gain=float(policy[11:])
            hook=m.core.inj.register_forward_hook(lambda mod,args,out:out*gain)
        hold=states[t+44]
        if oracle:
            hold=h
            for k in range(1,45):
                hold=update(hold,xa,t+k)
        held=(read(hold)==ya).all(1)
        for d in ([1,2,4,8,44] if pulse else [44]):
            v=h
            tail=torch.zeros_like(i)
            trace={}
            for k in range(1,45):
                v=update(v,xb if k<=d else xa,t+k)
                if (t+k)%16==0:
                    trace[t+k]=stats(v)
                hit=read(v)==yb
                tail=(tail+1)*((hit|~suffix).all(1))
            stable=(tail>=8)&hit.all(1)
            joint=old.all(1)&stable&held
            lat=45-tail-(n-1-i)
            excess=[v if ok else None for v,ok in zip(lat.tolist(),stable.tolist())]
            row['cells'][d if pulse else t]=dict(old=int(old.all(1).sum()),hold=int(held.sum()),
                stable=int(stable.sum()),joint=int(joint.sum()),damage=float((~hit)[safe].float().mean()) if safe.any() else None,
                excess=excess,norm=stats(h),end=stats(v),changed_trace=trace)
        if hook:
            hook.remove()
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    tmp.replace(dest)
    print(dest.name,[v['joint'] for v in row['cells'].values()],flush=True)

def best():
    return max(CAPS,key=lambda a:(median(json.loads(target(j,12,a).read_text())['cells']['128']['joint'] for j in PRIMARY),int(a[3:])))

def batch(jobs):
    jobs=[j for j in jobs if not target(*j).exists()]
    if jobs:
        with ProcessPoolExecutor(8) as pool:
            list(pool.map(run,jobs,chunksize=1))

if __name__=='__main__':
    verify()
    OUT.mkdir(exist_ok=True)
    batch([(j,12,a) for a in FIRST for j in PRIMARY])
    print('Primary complete',best(),flush=True)
    batch([(j,n,'pulse_'+best()) for n in [12,24] for j in PRIMARY])
    batch([(j,12,a) for a in REST for j in PRIMARY])
    batch([(j,24,a) for a in FIRST+REST for j in PRIMARY])
    batch([(j,n,a) for n in [12,24] for a in ['raw','cap56','cap80','oracle_a0.25','oracle_norm56'] for j in JOBS if j not in PRIMARY])
