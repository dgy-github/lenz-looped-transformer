"""Describe recovery in verified CPU replays. All time slices are zero-based."""
import csv
from statistics import median
import numpy as np
import torch
from recovery_replay import OUT,HASH,r

def fraction(a,b):
    return a/b if b else None

def recovery(window):
    # Return confirmation offset after +44 and any subsequent relapse.
    count=0
    for i,correct in enumerate(window,1):
        count=count+1 if correct else 0
        if count==8:
            return i,not window[i:].all()
    return None,False

def analyze(path):
    saved=torch.load(path,weights_only=True)
    assert saved['protocol']==HASH
    ref=saved['result']
    ok=saved['ok'].numpy()
    assert ok.shape==(512,4096)
    _,flips,off,_=r.schedule(24)
    starts=64+64*np.arange(63)[:,None]+off.numpy()
    flips=flips.numpy()
    first=dict(warmup=0,flip=0,hold=0,wait=0,complete=0)
    misses=wrong=eligible=relapse=follow=next_ok=fixed=fast=any_miss=repeat=0
    lat=[]
    for row,ts,fs in zip(ok,starts.T,flips.T):
        kind=np.full(4096,3,dtype=np.int8)
        kind[:56]=-1
        kind[56:64]=0
        for t,f in zip(ts,fs):
            if f:
                kind[t:t+36]=-1
                kind[t+36:t+44]=1
            else:
                kind[t:t+44]=2
        bad=np.flatnonzero((kind>=0)&~row)
        first[('warmup','flip','hold','wait')[kind[bad[0]]] if bad.size else 'complete']+=1
        times=ts[fs].tolist()+[4096]
        cases=0
        for t,end in zip(times,times[1:]):
            if not row[t-1] or row[t+36:t+44].all():
                continue
            cases+=1
            if row[t+43]:
                continue
            wrong+=1
            w=row[t+44:end]
            if len(w)<8:
                continue
            eligible+=1
            delay,lost=recovery(w)
            if len(w)>=16:
                fixed+=1
                fast+=int(delay is not None and delay<=16)
            if delay is not None:
                lat.append(delay)
                relapse+=int(lost)
            elif end<4096:
                follow+=1
                next_ok+=int(row[end+36:end+44].all())
        misses+=cases
        any_miss+=cases>0
        repeat+=cases>1
    assert first['complete']==512*ref['4096']['complete']
    assert misses==sum(s['pre']-s['hold_pre']-s['joint'] for s in ref['slots'])
    return dict(seed=ref['model']['seed'],misses=misses,correct44=misses-wrong,wrong44=wrong,
        eligible=eligible,recovered=len(lat),relapses=relapse,fixed16=fixed,fast16=fast,
        followed=follow,next_ok=next_ok,latency=median(lat) if lat else None,**first,
        any_miss_pct=any_miss/512,repeated_pct=repeat/512,correct44_pct=fraction(misses-wrong,misses),
        coverage_pct=fraction(eligible,wrong),recovery_pct=fraction(len(lat),eligible),
        relapse_pct=fraction(relapse,len(lat)),maintained_pct=fraction(len(lat)-relapse,eligible),
        within16_pct=fraction(fast,fixed),next_target_pct=fraction(next_ok,follow))

def report():
    rows=[analyze(p) for p in sorted(OUT.glob('*.pt'))]
    assert len(rows)==len(set(x['seed'] for x in rows))==10
    with open(r.ROOT/'RECOVERY_RESULTS.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines=['# Recovery after missed switches at n=24','',
        'Ten verified replays, 512 streams per seed. Counts are per seed. CSV rates are fractions.',
        'A miss requires a correct pre-state and an error at +37 through +44.',
        'Recovery requires eight consecutive correct steps after an incorrect +44 before the next flip or end.',
        'Latency counts steps after +44. Relapse is conditional on recovery. Maintained uses all eligible cases.',
        'Within16 requires 16 available steps. Next target uses eligible unresolved cases with a subsequent flip.',
        'First failures are classified by the first scored error. Wait includes gaps after scoring windows.',
        '', '|Metric|Median|Min|Max|Defined seeds|','|---|---:|---:|---:|---:|']
    for key in list(rows[0])[1:]:
        vals=[x[key] for x in rows if x[key] is not None]
        if not vals:
            lines.append(f'|{key}|NA|NA|NA|0|')
            continue
        fmt='.2%' if key.endswith('_pct') else 'g'
        lines.append('|'+key+'|'+'|'.join(format(v,fmt) for v in (median(vals),min(vals),max(vals)))+f'|{len(vals)}|')
    (r.ROOT/'RECOVERY_RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Recovery report complete')

if __name__=='__main__':
    report()
