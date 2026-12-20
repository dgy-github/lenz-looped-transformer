"""Ten-seed report plus fresh-only sensitivity and A1/A4 checks."""
import json
from statistics import mean, pstdev, median
import torch
from time_only_eval import GROUPS, quantiles
from time_only_train import ROOT, MODES, SEEDS, digest, Model, verify

TR,IN,EX,_ = GROUPS.values()
ALL = TR+IN+EX


@torch.no_grad()
def probe(info):
    path = ROOT/info['path']
    assert digest(path)==info['sha256']
    m = Model('baseline',None)
    m.load_state_dict(torch.load(path,weights_only=True))
    m.eval()
    torch.manual_seed(2026)
    bits = torch.randint(2,(512,12))
    y = bits.cumsum(1)%2
    suffix = torch.arange(12)[None,:]>=torch.randint(4,8,(512,1))
    x = m.pre(m.emb(bits))
    h = x
    out = {}
    def pred(v):
        return m.head(m.cn(v)).argmax(-1)
    for t in range(1,129):
        h = h+m.core(h,x)
        if t not in (32,64,128):
            continue
        keep = (pred(h)==y).all(1)
        if not keep.any():
            out[t] = None
            continue
        z = h[keep]
        noise = torch.randn_like(z)
        rec = {}
        for s in (0,.1,.25,.5,1,1.5,2,3):
            v = z+s*noise
            for _ in range(44):
                v = v+m.core(v,x[keep])
            rec[s] = float(((pred(v)==y[keep])|~suffix[keep]).all(1).float().mean())
        rates = list(rec.values())
        a = out[t] = dict(count=len(z), recovery=rec,
            plateau=abs(rec[0]-rec[.25])<=.05 and any(p-q>=.3 for p,q in zip(rates[1:],rates[2:])))
        z = z[:16]
        anchor = x[keep][:16]
        a['relative_update'] = float((m.core(z,anchor).flatten(1).norm(dim=1)/z.flatten(1).norm(dim=1)).mean())
        for centered in (False,True):
            def project(v):
                return v-v.mean(-1,keepdim=True) if centered else v
            def fn(v):
                w = z+project(v-z)
                return project(w+m.core(w,anchor))
            def unit(v):
                return v/v.flatten(1).norm(dim=1).clamp_min(1e-12)[:,None,None]
            v = unit(project(torch.randn_like(z)))
            for _ in range(12):
                jv = torch.autograd.functional.jvp(fn,z,v)[1]
                v = unit(torch.autograd.functional.vjp(fn,z,jv)[1])
            a['centered' if centered else 'raw'] = torch.autograd.functional.jvp(fn,z,v)[1].flatten(1).norm(dim=1).tolist()
    return out


def metrics(row):
    a=row['12']
    def rate(ts,k='strict'):
        return mean(a[str(t)][k] for t in ts)
    def delay(ts):
        return quantiles([x for t in ts for x in a[str(t)]['excess']])[1]
    hold = rate(ALL,'hold_end')
    r = dict(seed=row['model']['seed'],hold=hold,decay=rate(ALL,'hold_start')-hold,
             trained=rate(TR),interp=rate(IN),extra=rate([52,64]),damage=rate(ALL,'damage'))
    for t in EX:
        r[str(t)]=rate([t])
    for label,ts in [('trained',TR),('interp',IN),('64',[64])]:
        r[label+'_pulse']=[mean(a[str(t)]['pulses'][i] for t in ts) for i in range(5)]
    return r


def report(rows,lines):
    groups = [[r for r in rows if r['model']['method']==m] for m in MODES]
    stats = [[metrics(r) for r in g] for g in groups]
    def vals(i,k):
        return [v[k] for v in stats[i]]
    def mu(i,k):
        return mean(vals(i,k))
    def wins(i,k):
        return mu(0,k)-mu(i,k)>2*max(pstdev(vals(0,k)),pstdev(vals(i,k)))
    def delay(ts):
        return quantiles([x for r in groups[0] for t in ts for x in r['12'][str(t)]['excess']])[1]
    lines.extend(['','|Arm|Seed|Hold|Decay|T1 seed|Trained|Interp|52|64|96|128|Damage|','|---|---|---|---|---|---|---|---|---|---|---|---|'])
    for i,g in enumerate(stats):
        for v in g:
            v['pass']=v['hold']>=mu(2,'hold')-.1 and v['decay']<.05
            lines.append('|'+MODES[i]+'|'+str(v['seed'])+'|'+'|'.join(str(round(v[k],4)) if k!='pass' else str(v[k]) for k in ['hold','decay','pass','trained','interp','52','64','96','128','damage'])+'|')
    d=delay(TR)
    gates=[mean(vals(i,'pass'))>=.8 for i in range(4)]
    pulses = [[mean(x[j] for x in vals(0,k)) for j in range(5)] for k in ('trained_pulse','interp_pulse')]
    tests=dict(T1=gates[0],T2=gates[0] and mu(0,'trained')>=.7 and d is not None and d<=8,
        T3=gates[0] and gates[1] and abs(mu(0,'interp')-mu(0,'trained'))<=.15 and wins(1,'interp'),
        T4=gates[0] and d is not None and all(mu(0,str(t))>=.5 and delay([t]) is not None and delay([t])<=2*d for t in [52,64]),
        T5=all(max(p[:2])<=.1 and p==sorted(p) and p[3]>=.5 for p in pulses),
        T6=mu(0,'damage')<=.02,T7=wins(3,'interp') or wins(3,'extra'))
    lines.extend(['',str(tests),'',f'Hold gates in arm order {gates}. Median excess steps for trained, 52, 64 = {d}, {delay([52])}, {delay([64])}. None denotes censored.','',f'Pulse curves {pulses}'])
    return sorted((v for v in stats[0] if v['pass']),key=lambda v:(-v['interp'],v['seed']))


if __name__=='__main__':
    verify()
    torch.set_num_threads(1)
    rows=json.loads((ROOT/'results_time_only.json').read_text())
    assert len(rows)==40
    lines=['# Fixed 44-step timing experiment','', '## All ten seeds including three exploratory seeds']
    ranked=report(rows,lines)
    lines.extend(['','## Seven fresh seeds only (sensitivity)'])
    report([r for r in rows if r['model']['seed'] not in SEEDS],lines)
    probes={}
    if ranked:
        for i in {0,(len(ranked)-1)//2}:
            seed=ranked[i]['seed']
            info=next(r['model'] for r in rows if r['model']['seed']==seed and r['model']['method']==MODES[0])
            probes[seed]=probe(info)
    (ROOT/'time_only_diagnostics.json').write_text(json.dumps(probes,indent=2))
    (ROOT/'TIME_ONLY_RESULTS.md').write_text('\n'.join(lines)+'\n')
