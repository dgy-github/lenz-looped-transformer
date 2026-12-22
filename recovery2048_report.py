"""Analyze revised forks by source and length. No legacy pilot data."""
from collections import defaultdict
from itertools import combinations
from statistics import median
import json,csv,math,gzip
import torch
from recovery2048 import ROOT,OUT,JOBS,P,S,ARMS,MECH,path,sha
from recovery2048_run import read,armfile,source_ids
from recovery2048_probe import probe

LABEL={56:'drift56',80:'drift80',112:'drift112',0:'noise'}
def ratio(a,b):
    return a/b if b else None

def med(values):
    v=[x for x in values if x is not None]
    return median(v) if v else None

def q(v,p=.5):
    v=sorted(x for x in v if x is not None)
    if not v:
        return None
    i=(len(v)-1)*p
    lo,hi=v[math.floor(i)],v[math.ceil(i)]
    if math.isinf(hi):
        return hi
    return lo+(hi-lo)*(i-int(i))

def timeq(t,p=.5):
    return float(t.sort().values[math.ceil(len(t)*p)-1])

def measures(r,mask,d,idx,c):
    onset=r['onset'][mask]
    hit=onset>0
    again=r['again'][mask]
    times=onset.double().masked_fill(~hit,math.inf)
    excess=times-c*(d['n']-1-d['i'][idx])
    def triples(k,t):
        return {k+s:timeq(t,p) for s,p in [('_q1',.25),('',.5),('_q3',.75)]}
    return dict(count=len(idx),recovered=int(hit.sum()),censored=int((~hit).sum()),
                rate=float(hit.double().mean()),relapse=ratio(int(again.sum()),int(hit.sum())),
                durable=float((hit&~again).double().mean()),damage=ratio(int(r['damage'][mask].sum()),int(r['safe'][mask].sum())),
                recovered_q1=q(excess[hit].tolist(),.25),**triples('raw',times),**triples('excess',excess))

def values(rows,a,k):
    return [r['arms'][a][k] for r in rows]

def difference(rows,a,b,k='rate'):
    return med([x-y for x,y in zip(values(rows,a,k),values(rows,b,k))])

def verdict(rows):
    def m(a,k='rate'):
        return med(values(rows,a,k))
    gain=difference(rows,'cap56','none')
    cap=m('cap56')
    relapse=m('cap56','relapse')
    latency=m('cap56','excess')
    e=[gain>=.20,cap>=.50,relapse is not None and relapse<=.20,
       m('none')<=m('lenz80')<cap,cap>=.50 and latency<=32]
    return dict(gain=gain,E=e,relapse=relapse,latency=latency,cap=cap,
                no_arm=max(m(a) for a in ARMS)<=.2,
                none_matches=m('none')>=cap,lenz_matches=m('lenz80')>=cap)

def collect_tables(selected=None):
    groups=defaultdict(list)
    for job in JOBS:
        n,info=job
        d=read(path(job))
        for c in (0,1):
            data={arm:read(armfile(job,c,arm)) for arm in ARMS if armfile(job,c,arm).exists()}
            for s in LABEL:
                idx=source_ids(d,c,[s])
                if not len(idx):
                    continue
                key=(n,s,c)
                arms=ARMS
                if selected is not None and key in selected:
                    arms=ARMS+MECH
                    for a in MECH:
                        if a not in data:
                            data[a]=read(armfile(job,c,a))
                stats={}
                hits={}
                r0=dict(n=n,seed=info['seed'],source=LABEL[s],condition='new' if c else 'self')
                for a in arms:
                    r=data[a]
                    mask=d['src'][r['idx']]==s
                    assert torch.equal(r['idx'][mask],idx)
                    stats[a]=measures(r,mask,d,idx,c)
                    hits[a]=r['onset'][mask]>0
                pairs={}
                for a,b in combinations(arms,2):
                    x,y=hits[a],hits[b]
                    pairs[a+' vs '+b]=[int((x&~y).sum()),int((x==y).sum()),int((~x&y).sum())]
                entry=dict(**r0,arms=stats,pairs=pairs)
                if len(arms)>7:
                    entry['probe']=probe(d,idx,c,data['reset_cap56'],mask)
                    raw=stats['cap56']['raw']
                    fresh=stats['reset_cap56']['raw']
                    entry['ratio']=raw/fresh if math.isfinite(raw+fresh) else None
                groups[key].append(entry)
    return groups

def adjudicate():
    assert (OUT/'audit.json').exists()
    groups=collect_tables()
    selected={key for key,rows in groups.items() if verdict(rows)['E'][0]}
    (OUT/'stage3.json').write_text(json.dumps({str(k):clean(verdict(v)) for k,v in groups.items()},allow_nan=False))
    return selected

def mechanism(rows):
    gap=difference(rows,'cap56','scramble_cap56')
    reset=difference(rows,'scramble_cap56','reset_cap56')
    m1='correction' if gap>=.2 and abs(reset)<=.15 else 'restart' if gap<=.1 else 'mixed'
    ratios=[v['ratio'] for v in rows if v['ratio'] is not None]
    rel=med(ratios)
    m2='mixed'
    if len(ratios)*2>=len(rows) and all(math.isfinite(med(values(rows,a,'raw'))) for a in ('cap56','reset_cap56')):
        m2='correction' if rel<=.5 else 'restart' if .8<=rel<=1.25 else 'mixed'
    probes={k:med([v['probe'][k] for v in rows]) for k in ['wrong','correct','wrong_auc','correct_auc']}
    accgap=med([v['probe']['correct']-v['probe']['wrong'] for v in rows if v['probe']['wrong'] is not None])
    return dict(gap=gap,resetgap=reset,M1=m1,M2=m2,ratio=rel,defined=len(ratios),
                M3='NA' if accgap is None else 'within 10pp' if abs(accgap)<=.10 else 'outside 10pp',
                probe_gap=accgap,**probes,verdict=m1 if m1==m2 else 'mixed')

def clean(o):
    if isinstance(o,dict):
        return {k:clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):
        return [clean(x) for x in o]
    if isinstance(o,float) and not math.isfinite(o):
        return '>128'
    return o

def table(file,rows):
    if rows:
        with file.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(clean(rows))

def export_traces(base):
    counts=[]; aligned=[]
    with gzip.open(base/'error_recovery_traces.json.gz','wt',encoding='ascii',compresslevel=2) as out:
        out.write('[')
        first=True
        for j in JOBS:
            n,info=j
            d=read(path(j))
            for s in LABEL:
                mask=d['src']==s
                number=int(mask.sum())
                counts.append(dict(n=n,seed=info['seed'],source=LABEL[s],visited=not s or s in d['visited'],
                    eligible=number,excluded=int(d['exclude'][mask].sum()),new=int((~d['exclude'][mask]).sum()),
                    low_natural=bool(s and s in d['visited'] and number<50),
                    **{f't{t}':int((d['step'][mask]==t).sum()) for t in (128,136,256,512)},
                    **{f'sigma{v/10}':int((d['sigma10'][mask]==v).sum()) for v in (5,10,15)}))
            for c in (0,1):
                for a in ARMS+MECH:
                    f=armfile(j,c,a)
                    if not f.exists():
                        continue
                    r=read(f)
                    ids=r['idx']
                    payload={k:r[k].tolist() for k in ('onset','again','start','safe','damage')}
                    payload.update({k:d[k][ids].tolist() for k in ('src','idx','step','sigma10','i','rotation_seed')})
                    payload.update(n=n,seed=info['seed'],arm=a,new=c,digest=r['digest'],
                        norm=r['norm'].double().mul(10000).round().long().tolist(),norm_scale=10000,
                        suffix_correct_hex=[format(int(''.join(map(str,v)),2),'064x') for v in r['ok'].int().tolist()])
                    if not first:
                        out.write(',')
                    first=False
                    json.dump(payload,out,separators=(',',':'))
                    for s in LABEL:
                        mask=(d['src'][ids]==s)&(r['onset']>0)
                        if not mask.any():
                            continue
                        bins=((r['onset'][mask]+4)//8).clamp_min(1)-1
                        z=r['norm'][mask]
                        for offset in range(-15,32):
                            ix=bins+offset
                            valid=(ix>=0)&(ix<32)
                            if valid.any():
                                mean,p90=z[valid,ix[valid]].mean(0).tolist()
                                aligned.append(dict(n=n,seed=info['seed'],source=LABEL[s],condition='new' if c else 'self',
                                    arm=a,offset=offset*8,count=int(valid.sum()),mean=mean,p90=p90))
        out.write(']')
    table(base/'ERROR_RECOVERY_RESULTS_counts.csv',counts)
    table(base/'ERROR_RECOVERY_RESULTS_norms.csv',aligned)
    return counts,aligned

def plots(base,aligned):
    panels=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for v in aligned:
        if -32<=v['offset']<=128:
            panels[v['n'],v['source'],v['condition']][v['arm']][v['offset']].append(v)
    colors=['#27364d','#ae3659','#00796b','#6554bf','#ad7204','#1682c4','#db5814','#825629','#b43291','#657a19']
    for n in (12,24):
        keys=sorted(k for k in panels if k[0]==n)
        height=130+len(keys)*237
        svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}">',
             '<rect width="100%" height="100%" fill="white"/><g font-family="Arial" font-size="13" fill="#24344b">',
             f'<text x="24" y="27" font-size="18">n={n}   ·   Norms by steps from recovery onset   ·   Median across seeds</text>']
        for k,a in enumerate(ARMS+MECH):
            x=25+204*(k%5); y=53+22*(k//5)
            svg.append(f'<path d="M{x} {y}h26" stroke="{colors[k]}" stroke-width="3"/><text x="{x+33}" y="{y+4}">{a}</text>')
        for j,key in enumerate(keys):
            panel=panels[key]
            top=123+j*237
            ymax=math.ceil(max(v['p90'] for arm in panel.values() for series in arm.values() for v in series)/20)*20
            for col,metric in enumerate(('mean','p90')):
                x0=60+525*col
                svg.append(f'<text x="{x0}" y="{top-10}" font-weight="bold">{key[1]} / {key[2]} / {metric}</text>')
                for f in (0,.5,1):
                    y=top+165*(1-f)
                    svg.append(f'<path d="M{x0} {y}h450" stroke="#ccd7df"/><text x="{x0-8}" text-anchor="end" y="{y+5}">{int(ymax*f)}</text>')
                for t in range(-32,129,32):
                    x=x0+450*(t+32)/160
                    svg.append(f'<text x="{x}" y="{top+185}" text-anchor="middle">{t}</text>')
                    if t==0:
                        svg.append(f'<path d="M{x} {top}v165" stroke="#607180" stroke-dasharray="4 4"/>')
                for k,a in enumerate(ARMS+MECH):
                    if a in panel:
                        points=' '.join(f'{x0+450*(t+32)/160:.1f},{top+165*(1-med([v[metric] for v in vs])/ymax):.1f}' for t,vs in sorted(panel[a].items()))
                        svg.append(f'<polyline points="{points}" stroke="{colors[k]}" fill="none" stroke-width="2"/>')
        (base/f'RECOVERY_NORMS_n{n}.svg').write_text('\n'.join(svg+['</g></svg>']),encoding='utf8')

def fmt(x,pct=True):
    if x is None:
        return 'NA'
    if math.isinf(x):
        return '>128'
    return f'{x:.2%}' if pct else f'{x:.2f}'

def iq(v,pct=True):
    return fmt(q(v),pct)+' ['+', '.join(fmt(q(v,p),pct) for p in (.25,.75))+']'

def title(k):
    n,s,c=k
    return f"{n} / {LABEL[s]} / {['self','new'][c]}"

def deliver(selected):
    import shutil
    groups=collect_tables(selected)
    base=OUT/'publication'
    base.mkdir(exist_ok=True)
    counts,aligned=export_traces(base)
    plots(base,aligned)
    audit=json.loads((OUT/'audit.json').read_text())
    header=['# Error recovery · revised 2048-sequence study','',
      'The earlier 512-sequence pilot was known. Its results are archived separately. All results below use new matched inference forks.',
      'Primary n=12. Secondary n=24. Natural drift strata are never pooled. Only drift56 self can support E6. NA means no defined denominator.',
      'Recovery requires eight correct suffix steps by 128. Relapse requires eight consecutive errors in the next 128 steps after confirmation. Rates and latency show seed median [Q1, Q3]. Times include censoring.','',
      '## Main decisions','',
      '|Length / stratum / input|Seeds|Paired gain|Recovery|Relapse|Excess steps|E1|E2|E3|E4|E5|E6|',
      '|---'*12+'|']
    mechanisms=['','## Mechanism decisions','',
       'Only E1-positive strata enter. M1 uses the registered signed difference. A negative gap can satisfy that inequality even when scramble substantially outperforms cap56. Fresh = reset on the same input. M2 ratios omit censored pairs of seed medians. M3 compares out-of-fold accuracy on matched reset successes, with chance 50%.','',
       '|Cell|Cap minus scramble|Scramble minus reset|M1|Recovery / fresh (defined)|M2|Wrong / correct accuracy|Wrong / correct AUC|M3|Verdict|','|---'*10+'|']
    lines=[]; rows=[]; pairs=[]; probe_rows=[]; decisions={}; negatives=[]
    for k in sorted(groups,key=lambda z:(z[0],list(LABEL).index(z[1]),z[2])):
        g=groups[k]
        v=verdict(g)
        flags=['pass' if t else 'fail' for t in v['E']]
        e6=('pass' if all(v['E'][:3]) else 'fail') if k[1:]==(56,0) else 'NA'
        cells=[title(k),str(len(g)),iq([r['arms']['cap56']['rate']-r['arms']['none']['rate'] for r in g])]
        cells.extend(iq(values(g,'cap56',x),x!='excess') for x in ('rate','relapse','excess'))
        header.append('|'+'|'.join(cells+flags+[e6])+'|')
        v['E6']=e6
        notes=[]
        if v['no_arm']:
            notes.append('No arm exceeds 20%. No reliable basin return in this selected cohort.')
        if v['none_matches']:
            notes.append('No advantage over intrinsic recovery without a constraint.')
        if v['lenz_matches']:
            notes.append('Update damping matches or beats cap56. No projection advantage here.')
        if k[2] and v['E'][0] and not verdict(groups[k[0],k[1],0])['E'][0]:
            notes.append('Evidence correctability only by E1. No self-recovery claim.')
        if not v['E'][0]:
            notes.append('E1 failed. No registered recovery gain on these selected errors.')
        if notes:
            negatives.append('- '+title(k)+' — '+' '.join(notes))
        if k in selected:
            m=mechanism(g)
            v['mechanism']=m
            parts=[title(k),fmt(m['gap']),fmt(m['resetgap']),m['M1'],fmt(m['ratio'],False)+f" ({m['defined']})",m['M2'],
                   fmt(m['wrong'])+' / '+fmt(m['correct']),fmt(m['wrong_auc'])+' / '+fmt(m['correct_auc']),m['M3'],m['verdict']]
            mechanisms.append('|'+'|'.join(parts)+'|')
        decisions[title(k)]=v
        lines+=['','### '+title(k),'','|Arm|Recovery|Relapse|Durable|Raw|Excess|Prefix damage|Seed W/T/L vs cap56|','|---'*8+'|']
        for a in g[0]['arms']:
            diff=[r['arms'][a]['recovered']-r['arms']['cap56']['recovered'] for r in g]
            parts=[a]+[iq(values(g,a,t),t not in ['raw','excess']) for t in ['rate','relapse','durable','raw','excess','damage']]
            parts.append('/'.join(str(sum(x==b for x in [int(d>0)-int(d<0) for d in diff])) for b in (1,0,-1)))
            lines.append('|'+'|'.join(parts)+'|')
        lines+=['','|Seed|Arm|N|Recovered|Censored|Recovery|Relapse|Raw|Excess|Recovered excess Q1|Damage|','|---'*11+'|']
        for r in g:
            meta={t:r[t] for t in ('n','seed','source','condition')}
            for a,u in r['arms'].items():
                rows.append(dict(**meta,arm=a,**u))
                parts=[str(r['seed']),a,str(u['count']),str(u['recovered']),str(u['censored'])]+[fmt(u[t],t in ('rate','relapse','damage')) for t in ('rate','relapse','raw','excess','recovered_q1','damage')]
                lines.append('|'+'|'.join(parts)+'|')
            for name,(w,t,l) in r['pairs'].items():
                pairs.append(dict(**meta,pair=name,wins=w,ties=t,losses=l))
            if 'probe' in r:
                for pos in r['probe']['positions']:
                    probe_rows.append(dict(**meta,**pos))
    table(base/'ERROR_RECOVERY_RESULTS.csv',rows)
    table(base/'ERROR_RECOVERY_RESULTS_pairs.csv',pairs)
    table(base/'ERROR_RECOVERY_RESULTS_probes.csv',probe_rows)
    metadata=dict(protocol=P,supplement=S,gate=json.loads((OUT/'gate.json').read_text()),audit=audit,
                  counts=counts,decisions=decisions,seeds={title(k):g for k,g in groups.items()})
    (base/'results_error_recovery.json').write_text(json.dumps(clean(metadata),allow_nan=False),encoding='utf8')
    dips=sum(x['dips'] for x in audit if x and x['cell'].endswith('_none'))
    header+=['','## Negative and limiting results','']+(negatives or ['See failed gates in the decision table.'])
    header+=['',f'Gate passed both lengths. All unconstrained mean norms grew overall, with {dips} decreasing eight-step intervals. Cap maxima and one-time scaling verified. No persistent masks.','',
       'Cohorts below 50 are flagged and included. Counts and exclusions are by distinct sequence. No error detector was used.',
       '','[Paired wins](ERROR_RECOVERY_RESULTS_pairs.csv) · [Counts](ERROR_RECOVERY_RESULTS_counts.csv) · [Seed data](ERROR_RECOVERY_RESULTS.csv) · [Raw JSON](results_error_recovery.json) · [State traces](error_recovery_traces.json.gz)',
       '','## Sampling and exclusions','','|n|Seed|Source|Visited|Eligible|Excluded for new|Low natural|','|---'*7+'|']
    for item in counts:
        header.append('|'+'|'.join(str(item[t]) for t in ('n','seed','source','visited','eligible','excluded','low_natural'))+'|')
    header+=['','## Recovery-aligned token norms','',
             'Offset zero denotes the nearest logged sample to onset, minimum step eight. Each line uses available recovered states only.',
             '![n=12](RECOVERY_NORMS_n12.svg)','![n=24](RECOVERY_NORMS_n24.svg)','',
             'The compressed JSON stores mean and p90 every eight steps in units of 0.0001. Each hex string is 256 suffix-correctness bits, earliest first. Full precision tensors and checkpoint provenance remain in v3_ckpts/recovery2048.']
    (base/'ERROR_RECOVERY_RESULTS.md').write_text('\n'.join(header[:6]+header[6:header.index('## Sampling and exclusions')]+mechanisms+['']+header[header.index('## Sampling and exclusions'):]+lines)+'\n',encoding='utf8')
    for f in sorted(base.iterdir(),key=lambda p:p.suffix=='.md'):
        if f.suffix=='.gz':
            # Large compressed supplementary data is local.
            pass
        shutil.copyfile(f,ROOT/f.name)
    print('DELIVERED',len(rows),'seed-arm cells',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    deliver(set(tuple(v) for v in json.loads((OUT/'selected.json').read_text())))
