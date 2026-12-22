"""Paired combination analysis. Partial runs adjudicate only complete cells."""
from collections import defaultdict
import sys
import torch
import numpy as np
from recovery_combo import JOBS,REFS,PAIRS,PROTOCOL,ROOT,path_for,dest,sha
from error_recovery_report import write,q,ratio

def report(partial=False):
    torch.set_num_threads(1)
    rows=[]
    groups=defaultdict(list)
    finished=0
    for info,n in JOBS:
        p=path_for(info,n)
        src=torch.load(p,weights_only=True)['source'].numpy()
        digest=sha(p)
        masks={'natural':src>=56,'perturb':src<56}
        masks.update({f'cap{s}':src==s for s in (56,80,112)})
        for c in (0,1):
            def read(arm):
                d=torch.load(dest(p,c,arm),weights_only=True)
                assert d['digest']==digest and d['arm']==arm and d['condition']==c
                if arm in PAIRS:
                    assert d['combo']==(*PAIRS[arm],PROTOCOL)
                return {k:v.numpy() for k,v in d.items() if torch.is_tensor(v)}
            refs={a:read(a) for a in REFS}
            for arm in PAIRS:
                if not dest(p,c,arm).exists():
                    assert partial
                    continue
                d=read(arm)
                finished+=1
                for key in ('minimum','initial','safe'):
                    assert all(np.array_equal(d[key],r[key]) for r in refs.values())
                for source,mask in masks.items():
                    if not mask.any():
                        continue
                    hit=mask&(d['onset']>0)
                    durable=hit&~d['again']
                    raw=d['onset'][hit]
                    r=dict(n=n,condition=['self','new'][c],source=source,seed=info['seed'],arm=arm,
                           total=int(mask.sum()),recovered=int(hit.sum()),censored=int((mask&~hit).sum()),
                           rate=hit[mask].mean(),relapse=ratio(d['again'][hit].sum(),hit.sum()),
                           durable=durable[mask].mean(),raw=q(raw)[1],excess=q(raw-d['minimum'][hit])[1],
                           harm=ratio(d['damage'][mask].sum(),d['safe'][mask].sum()))
                    for a,b in refs.items():
                        base=mask&(b['onset']>0)&~b['again']
                        r[a]=base[mask].mean()
                        r['gain_'+a]=(int(durable.sum())-int(base.sum()))/int(mask.sum())
                        r['wins_'+a]=int((durable&~base).sum())
                        r['losses_'+a]=int((base&~durable).sum())
                    rows.append(r)
                    groups[n,c,source,arm].append(r)
    print(f'{finished}/160 verified')
    if not rows:
        return
    name='RECOVERY_COMBO_'+('INTERIM' if partial else 'RESULTS')
    write(name+'.csv',rows)
    lines=['# Recovery after rescaling and continuous projection',f'{finished}/160 matched forks.',
           'Seed medians [Q1, Q3]. Gains are paired durable differences with seed wins/ties/losses. Times are conditional on recovery.',
           'Primary arm s25_cap56. Self uses unchanged input. Natural errors include all registered collection radii.',
           '', '|n|Input|Source|Arm|Seeds|Recovery|Relapse|Durable|Onset|Excess|Prefix damage|vs cap56|vs cap40|vs oracle|C1/C2/C3|',
           '|---'*15+'|']
    for (n,c,s,a),g in sorted(groups.items()):
        def vals(k):
            return [r[k] for r in g if r[k] is not None]
        def med(k):
            return q(vals(k))[1]
        def show(k):
            lo,m,hi=q(vals(k))
            if m is None:
                return 'NA'
            fmt='.1f' if k in ['raw','excess'] else '.2%'
            return f'{m:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]'
        parts=[str(n),g[0]['condition'],s,a,str(len(g))]
        parts.extend(show(k) for k in ['rate','relapse','durable','raw','excess','harm'])
        for b in REFS:
            k='gain_'+b
            v=np.array(vals(k))
            parts.append(show(k)+f' ({sum(v>0)}/{sum(v==0)}/{sum(v<0)})')
        criteria='incomplete'
        if len(vals('relapse'))==10:
            tests=[med('rate')>=.9,med('relapse')<.2,
                   min(med('gain_cap'+str(PAIRS[a][1])),med('gain_oracle_rescale'))>0]
            criteria='/'.join('pass' if t else 'fail' for t in tests)
        lines.append('|'+'|'.join(parts+[criteria])+'|')
    (ROOT/(name+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    report('--partial' in sys.argv)
