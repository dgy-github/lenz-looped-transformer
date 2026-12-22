"""Summarize paired forks without pooling lengths, sources or conditions."""
import csv
from collections import defaultdict
import numpy as np
import torch
from error_forks import ARMS,JOBS,OUT,path_for,dest,sha,HASH

def write(name,rows):
    with (OUT.parents[1]/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def q(v):
    a=[x for x in v if x is not None]
    return np.percentile(a,[25,50,75]).tolist() if a else [None]*3

def ratio(x,y):
    return float(x/y) if y else None

def report(partial=False):
    torch.set_num_threads(1)
    results,counts,aligned=[],[],[]
    groups=defaultdict(list)
    for info,n in JOBS:
        path=path_for(info,n)
        if not all(dest(path,c,a).exists() for c in (0,1) for a in ARMS):
            assert partial
            continue
        data=torch.load(path,weights_only=True)
        assert data['protocol']==HASH
        digest=sha(path)
        src=data['source'].numpy()
        ids=data['ids'].numpy()
        seed=info['seed']
        masks={'natural':src>=56,'perturb':src<56}
        for s in [56,80,112,5,10,15]:
            masks[f'cap{s}' if s>=56 else f'sigma{s/10}']=src==s
        for label,mask in masks.items():
            counts.append(dict(n=n,seed=seed,source=label,count=int(mask.sum()),
                anchors=len(set(ids[mask])),low_natural=label=='natural' and mask.sum()<50,
                **{f't{t}':int((mask&(data['t'].numpy()==t)).sum()) for t in (128,136,256,512)}))
        for c in (0,1):
            for arm in ARMS:
                d=torch.load(dest(path,c,arm),weights_only=True)
                assert d['digest']==digest and d['condition']==c and d['arm']==arm
                onset=d['onset'].numpy()
                hit=onset>0
                if arm=='cap56':
                    ref=hit.copy()
                for label,mask in masks.items():
                    if not mask.any():
                        continue
                    total=int(mask.sum())
                    got=mask&hit
                    count=int(got.sum())
                    relapse=int(d['again'].numpy()[got].sum())
                    raw=onset[got]
                    excess=raw-d['minimum'].numpy()[got]
                    key=dict(n=n,source=label,condition=['self','new'][c],arm=arm,seed=seed)
                    init=d['initial'].numpy()
                    row=dict(**key,total=total,initial=int(init[mask].sum()),recovered=count,
                        censored=total-count,rate=count/total,relapse=ratio(relapse,count),
                        durable=(count-relapse)/total,initial_wrong_rate=ratio((got&~init).sum(),(mask&~init).sum()),
                        harm=ratio(d['damage'].numpy()[mask].sum(),d['safe'].numpy()[mask].sum()),
                        wins=int((got&~ref).sum()),losses=int((mask&~hit&ref).sum()),
                        ties=int((mask&(hit==ref)).sum()),gain=(count-int(ref[mask].sum()))/total)
                    for metric,values in [('raw',raw),('excess',excess)]:
                        row.update(zip([metric+'_q1',metric,metric+'_q3'],q(values)))
                    results.append(row)
                    groups[n,label,c,arm].append(row)
                    if count and label in ('natural','perturb'):
                        bins=np.maximum(1,(raw+4)//8)-1
                        norms=d['norm'].numpy()[got]
                        for offset in range(-15,32):
                            ix=bins+offset
                            valid=(ix>=0)&(ix<32)
                            if valid.any():
                                z=norms[valid,ix[valid]].mean(0)
                                aligned.append(dict(**key,offset=offset*8,count=int(valid.sum()),mean=z[0],p90=z[1]))
    if not results:
        print('Waiting for a complete seed')
        return
    stem='ERROR_RECOVERY_'+('INTERIM' if partial else 'RESULTS')
    write(stem+'.csv',results)
    write(stem+'_counts.csv',counts)
    if aligned:
        write(stem+'_norms.csv',aligned)
    lines=['# Error recovery forks'+(' (partial)' if partial else ''),
           'Median [Q1, Q3] across eligible seeds. Times are conditional on recovery.',
           'W/T/L compares seed recovery against cap56. See CSV for paired state counts and provenance.',
           'Low-count natural seeds are included. E4 uses ordering only. E6 is restricted to natural self-recovery.']
    def fmt(v,pct=True):
        return ('NA' if v is None else (f'{v:.2%}' if pct else f'{v:.1f}'))
    for n in (12,24):
        for label in ('natural','perturb'):
            for c in (0,1):
                if not groups[n,label,c,'cap56']:
                    continue
                def values(a,k):
                    return [x[k] for x in groups[n,label,c,a]]
                def med(a,k):
                    return q(values(a,k))[1]
                lines+=['',f"## n={n} {label} {['self','new'][c]}",'',
                       '|Arm|Seeds|Recovery|Re-error|Excess|Durable|W/T/L|','|---|---|---|---|---|---|---|']
                for a in ARMS:
                    cells=[]
                    for k in ('rate','relapse','excess','durable'):
                        v=values(a,k)
                        lo,m,hi=[fmt(x,k!='excess') for x in q(v)]
                        cells.append(f'{m} [{lo}, {hi}] ({sum(x is not None for x in v)})')
                    g=np.array(values(a,'gain'))
                    lines.append('|'+ '|'.join([a,str(len(g)),*cells,f'{sum(g>0)}/{sum(g==0)}/{sum(g<0)}'])+'|')
                if partial:
                    continue
                cap=med('cap56','rate')
                base=med('none','rate')
                lens=med('lenz80','rate')
                gain=-med('none','gain')
                rr=med('cap56','relapse')
                ex=med('cap56','excess')
                tests=[gain>=.20,cap>=.50,rr is not None and rr<=.20,base<=lens<cap,ex is not None and ex<=32]
                lines+=['',f'Paired cap56 gain {fmt(gain)}. '+' '.join(f'E{i}={b}' for i,b in enumerate(tests,1)),
                    f'H11 proximity={abs(lens-base)<abs(lens-cap)}. H13 paired gain vs oracle {fmt(-med("oracle_rescale","gain"))}.']
                if label=='natural' and not c:
                    lines.append(f'E6 autonomous threshold={all(tests[:3])}.')
    (OUT.parents[1]/(stem+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(stem,len(results),flush=True)

if __name__=='__main__':
    import sys
    report('--partial' in sys.argv)
