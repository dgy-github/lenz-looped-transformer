"""Phase A. Run after selective_train.py or use --wait to queue diagnostics."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
import torch
from selective_train import OUT, ROOT, METHODS, SEEDS, digest
from run_v3 import Model, radial_containment

DUR = [1, 2, 4, 8, 16, 64]


def avg(x):
    return x.float().mean().item() if x.numel() else None


def latency(ok):
    stable = ok.unfold(0, 8, 1).all(-1)
    reached = stable.any(0)
    times = stable.int().argmax(0) + 1
    times[~reached] = 65
    return dict(n=times.numel(), reached=int(reached.sum()),
                median=int(times.median()) if times.numel() else None)


def threshold(curve):
    return next((d if d < 64 else 'permanent' for d,p in zip(DUR,curve) if p >= .5), None)


def diagnostics(m, radial, halt, n, batch):
    torch.manual_seed(2026)
    a = torch.randint(2, (batch,n))
    pos = torch.randint(4, n-4, (batch,))
    b = a.clone()
    b[torch.arange(batch),pos] ^= 1
    suffix = torch.arange(n)[None,:] >= pos[:,None]
    ya, yb = a.cumsum(1)%2, b.cumsum(1)%2
    assert torch.equal(ya != yb, suffix)
    xa, xb = m.pre(m.emb(a)), m.pre(m.emb(b))

    def update(h,x):
        u = m.core(h,x)
        return radial_containment(u,h,x,160.) if radial else u

    def predict(h):
        return m.head(m.cn(h))

    def one(state,x):
        h,prev,k,cap = state
        u = update(h,x)
        if halt and prev is not None:
            cos = (prev*u).sum(-1)/(prev.norm(dim=-1)*u.norm(dim=-1)+1e-6)
            good = (cos > .99) & (predict(h).softmax(-1).amax(-1) > .95)
            k = torch.where(good,k+1,0)
            cap = cap | (k >= 3)
        return h+u.masked_fill(cap[...,None],0),u,k,cap

    def init(x,t):
        state = (x,None,torch.zeros_like(a),torch.zeros_like(suffix))
        for _ in range(t):
            state = one(state,x)
        return state

    def roll(state,x,y=None,d=64):
        history = []
        for t in range(64):
            state = one(state,x if t<d else y)
            history.append(predict(state[0]).argmax(-1))
        return state,torch.stack(history)

    def down(pred,target,mask=suffix):
        return ((pred==target) | ~mask).all(-1)

    start = init(xa,32)
    h,prev,k,cap = start
    initial = predict(h).argmax(-1)
    keep = (initial==ya).all(-1)
    fresh = predict(init(xb,96)[0]).argmax(-1)
    paired = keep & (fresh==yb).all(-1)
    _,base = roll(start,xa)
    switched,pred = roll(start,xb)
    ok = down(pred,yb)
    safe = (~suffix) & (initial==ya)
    hold32,hold96 = avg(down(initial,ya)),avg(down(base[-1],ya))
    out = dict(n=n,batch=batch,kept=int(keep.sum()),paired=int(paired.sum()),
               hold32=hold32,hold96=hold96,decay=hold32-hold96,
               fresh=avg(down(fresh,yb)),switch=avg(ok[-1]),switch64=avg(ok[31]),
               conditional=avg(ok[-1,keep]),paired_success=int(ok[-1,paired].sum()),
               latency=latency(ok),conditional_latency=latency(ok[:,keep]),
               damage=avg((pred[-1]!=ya)[safe]),capture32=avg(cap))
    curve = []
    for d in DUR[:-1]:
        _,pulse = roll(start,xb,xa,d)
        curve.append(avg(down(pulse[-1],yb)))
    curve.append(avg(ok[-1]))
    out.update(pulses=curve,forward_threshold=threshold(curve))
    selected = ok[-8:].all(0)
    out['reverse_n'] = int(selected.sum())
    if selected.any():
        rev = tuple(v[selected] for v in switched)
        reverse = []
        for d in DUR:
            _,back = roll(rev,xa[selected],xb[selected],d)
            success = down(back,ya[selected],suffix[selected])
            reverse.append(avg(success[-1]))
        out.update(reverse=reverse,reverse_threshold=threshold(reverse),reverse_latency=latency(success))
        f,r = threshold(curve),threshold(reverse)
        out['gap_reverse_minus_forward'] = r-f if isinstance(r,int) and isinstance(f,int) else None
    if n != 24 or not keep.any():
        return out

    sub = tuple(v[keep] for v in start)
    noise = torch.randn_like(sub[0])
    recovery = {}
    for s in (0.,.1,.3,1.,2.,3.,5.):
        pert = (sub[0]+s*noise,*sub[1:])
        end,seq = roll(pert,xa[keep])
        good = (seq==ya[keep]).all(-1)
        recovery[str(s)] = dict(rate=avg(good[-1]),latency=latency(good),
            norm=avg(end[0].norm(dim=-1)),relative=avg((s*noise).flatten(1).norm(dim=1)/sub[0].flatten(1).norm(dim=1)))
    out['recovery'] = recovery
    rates = [v['rate'] for v in recovery.values()]
    out['plateau'] = abs(rates[0]-rates[2])<=.05 and any(p-q>=.3 for p,q in zip(rates[1:],rates[2:]))

    # One independent vector per sequence. Differentiate through the block only.
    z = sub[0][:16]
    x = xa[keep][:16]
    mask = one(sub,xa[keep])[3][:16,None].transpose(1,2)
    def step(v):
        return v+update(v,x).masked_fill(mask,0)
    out['relative_update'] = avg((step(z)-z).flatten(1).norm(dim=1)/z.flatten(1).norm(dim=1))
    out['frozen_jacobian'] = avg(mask)
    for projected in (False,True):
        def project(v):
            return v-v.mean(-1,keepdim=True) if projected else v
        def fn(v):
            return project(step(z+project(v-z)))
        def unit(v):
            return v/v.flatten(1).norm(dim=1).clamp_min(1e-12)[:,None,None]
        v = unit(project(torch.randn_like(z)))
        for _ in range(12):
            jv = torch.autograd.functional.jvp(fn,z,v)[1]
            v = unit(torch.autograd.functional.vjp(fn,z,jv)[1])
        sv = torch.autograd.functional.jvp(fn,z,v)[1].flatten(1).norm(dim=1)
        out['projected_sv' if projected else 'raw_sv'] = sv.tolist()
    return out


@torch.no_grad()
def run(job):
    method,seed,halt,batch = job
    torch.set_num_threads(1)
    tag = f"{method}_{seed}"
    meta = json.loads((OUT / (tag+'.json')).read_text())
    path = ROOT / meta['path']
    if digest(path) != meta['sha256']:
        raise ValueError(tag)
    m = Model('baseline',None)
    m.load_state_dict(torch.load(path,weights_only=True))
    m.eval()
    result = dict(model=meta,halt=halt)
    for n in (24,32):
        result[str(n)] = diagnostics(m,method=='lenz_radial',halt,n,batch)
    print(tag,halt,result['24']['switch'],flush=True)
    (OUT / f'{tag}_{halt}_{batch}.json').write_text(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    options = parser.parse_args()
    if options.smoke:
        run((METHODS[2],42,False,8))
        run((METHODS[2],42,True,8))
    else:
        while options.wait and not (OUT/'manifest.json').exists():
            time.sleep(10)
        jobs = [(m,s,h,512) for h in (False,True) for m in reversed(METHODS)
                if not (h and m=='lenz_radial') for s in SEEDS]
        with ProcessPoolExecutor(5) as pool:
            results = list(pool.map(run,jobs))
        (ROOT/'results_selective_a.json').write_text(json.dumps(results,indent=2))
