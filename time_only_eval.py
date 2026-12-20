"""Fixed-seed timing sweep with paired controls and censored latencies."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import torch
from time_only_train import OUT, ROOT, MODES, Model, digest, verify
from selective_diagnostics import diagnostics, avg

GROUPS = dict(trained=[8,16,24,36], interpolation=[10,18,32,40], extrapolation=[52,64,96,128], control=[14])
TIMES = sorted(sum(GROUPS.values(),[]))
PULSES = [1,2,4,8,96]


def threshold(rates):
    return next((d if d<96 else 'permanent' for d,v in zip(PULSES,rates)
                 if v is not None and v>=.5),None)


def quantiles(values):
    ordered = sorted(values,key=lambda v: float('inf') if v is None else v)
    return [ordered[round(q*(len(ordered)-1))] if ordered else None for q in (.25,.5,.75)]


@torch.no_grad()
def sweep(m,n,batch=512):
    torch.manual_seed(2026)
    a = torch.randint(2,(batch,n))
    pos = torch.randint(4,n-4,(batch,))
    b = a.clone()
    b[torch.arange(batch),pos] ^= 1
    suffix = torch.arange(n)[None,:]>=pos[:,None]
    ya,yb = a.cumsum(1)%2,b.cumsum(1)%2
    xa,xb = m.pre(m.emb(a)),m.pre(m.emb(b))
    def read(h):
        return m.head(m.cn(h)).argmax(-1)
    def roll(h,x,steps,restore=None,d=96,save=False):
        history,states = [],{}
        for t in range(steps):
            h = h+m.core(h,x if restore is None or t<d else restore)
            if save and t+1 in TIMES:
                states[t+1] = h
            history.append(read(h))
        return h,torch.stack(history),states
    _,base,states = roll(xa,xa,172,save=True)
    fresh = (roll(xb,xb,172)[1]==yb).all(-1)
    hold = ((base==ya)|~suffix).all(-1)
    result = dict(hold32=avg(hold[31]),decay=avg(hold[31])-avg(hold[-1]),
                  score=avg((base[n-1:]==ya).all(-1)),fresh96=avg(fresh[95]))
    for t,h in states.items():
        old = (base[t-1]==ya)
        paired = old.all(-1)&fresh[t+43]
        eligible = paired & (base[t+43]==ya).all(-1)
        safe = old & ~suffix
        duration = 44
        durations = PULSES if t <= 40 or t == 64 else [96]
        rates = []
        for d in durations:
            end,pred,_ = roll(h,xb,duration,xa,d)
            good = ((pred==yb)|~suffix).all(-1)
            stable = good[-8:].all(0)&(pred[-1]==yb).all(-1)
            rates.append(avg(stable))
        success = stable
        # Last correct run, counted from the first post-injection update.
        length = good.flip(0).long().cumprod(0).sum(0)
        lat = duration-length+1
        excess = lat-(n-1-pos)
        def censored(values):
            return [v if ok else None for v,ok in zip(values.tolist(),success.tolist())]
        raw,adj = censored(lat),censored(excess)
        r = dict(hold_start=avg(hold[t-1]),hold_end=avg(hold[t+43]),
                 paired_success=int((eligible&success).sum()),fresh=avg(fresh[t+43]),old=int(old.all(-1).sum()),paired=int(paired.sum()),eligible=int(eligible.sum()),
                 coverage=avg(eligible),strict_count=int(success.sum()),strict=rates[-1],
                 downstream=avg(good[-1]),unconditional_stable=avg(stable),damage=avg((pred[-1]!=ya)[safe]),
                 pulses=rates,threshold=threshold(rates),raw=raw,excess=adj,raw_q=quantiles(raw),
                 excess_q=quantiles(adj),horizon=duration,censored=adj.count(None),
                 reverse=None,reverse_threshold=None,hysteresis=None)
        if success.any() and len(durations)>1:
            back = []
            for d in durations:
                _,rev,_ = roll(end[success],xa[success],44,xb[success],d)
                stable_old = ((rev[-8:]==ya[success])|~suffix[success]).all(-1).all(0)
                back.append(avg(stable_old & (rev[-1]==ya[success]).all(-1)))
            r.update(reverse=back,reverse_threshold=threshold(back))
            if isinstance(r['threshold'],int) and isinstance(r['reverse_threshold'],int):
                r['hysteresis'] = r['reverse_threshold']-r['threshold']
        result[str(t)] = r
    return result


def evaluate(info):
    torch.set_num_threads(1)
    path = ROOT/info['path']
    if digest(path)!=info['sha256']:
        raise ValueError(path)
    m = Model('baseline',None)
    m.load_state_dict(torch.load(path,weights_only=True))
    m.eval()
    row = dict(model=info)
    for n in (12,24,32):
        dest = OUT / f"{path.stem}.delta44.n{n}.json"
        if not dest.exists():
            data = sweep(m,n)
            tmp = dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(data))
            tmp.replace(dest)
        row[str(n)] = json.loads(dest.read_text())
        print(path.stem,n,flush=True)
    row['score'] = sum(row[str(n)]['score'] for n in (12,24,32))/3
    return row


if __name__=='__main__':
    verify()
    if '--smoke' in sys.argv:
        torch.set_num_threads(1)
        data = sweep(Model('baseline',None),12,4)
        assert all(str(t) in data for t in TIMES)
        print('Timing sweep smoke passed')
    else:
        jobs = json.loads((OUT/'manifest.json').read_text())
        with ProcessPoolExecutor(6) as pool:
            rows = list(pool.map(evaluate,jobs))
        (ROOT/'results_time_only.json').write_text(json.dumps(rows,indent=2))
