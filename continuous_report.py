"""Summarize complete ten-seed groups only. Can run during inference with --partial."""
import json, sys, csv
from collections import defaultdict
from statistics import median, mean, pstdev
import numpy as np
from continuous_scale import OUT, ROOT, PRIMARY, CAPS, HASH, best, verify, torch
from continuous_probe import probe

verify()
groups=defaultdict(dict)
primary=PRIMARY[0]['method']
flat=[]
for p in OUT.glob('*.json'):
    row=json.loads(p.read_text())
    assert row['protocol']==HASH
    seed=row['model']['seed']
    model=row['model']['method']
    for t,c in row['cells'].items():
        key=(model,row['n'],row['arm'],int(t))
        groups[key][seed]=c
        lat=sorted(float('inf') if v is None else v for v in c['excess'])
        flat.append([*key,seed,*[c[k] for k in ['old','stable','hold','joint','damage']],c['norm'][0],
                     median(lat),c['excess'].count(None)])
partial='--partial' in sys.argv
name='CONTINUOUS_INTERIM' if partial else 'CONTINUOUS_RESULTS'
with (ROOT/(name+'.csv')).open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('model n arm step_or_pulse seed old stable hold joint damage norm median_excess censored'.split())
    w.writerows(sorted(flat))

def vals(k,field):
    return [c[field]/5.12 for c in groups[k].values()]

def med(arm,t,field='joint',family=primary):
    k=(family,12,arm,t)
    assert len(groups[k])==10,k
    return median(vals(k,field))

lines=['# Continuous scale control','', 'All rates in percent. Pulse rows use duration instead of injection step (44 = permanent). Wins compare joint counts vs raw per seed. Oracle policies see the evidence time.','',
       '|Family|n|Arm|Step|Joint median [IQR]|Joint mean ± SD|Stable median|Hold median|Wins|',
       '|---|---|---|---|---|---|---|---|---|']
for k,g in sorted(groups.items()):
    if len(g)!=10: continue
    m,n,a,t=k
    v=vals(k,'joint')
    l,u=np.percentile(v,[25,75])
    raw=groups.get((m,n,'raw',t),{})
    wins=sum(c['joint']>raw[s]['joint'] for s,c in g.items()) if len(raw)==10 and set(g)==set(raw) else '-'
    lines.append(f"|{m}|{n}|{a}|{t}|{median(v):.2f} [{l:.2f},{u:.2f}]|{mean(v):.2f} ± {pstdev(v):.2f}|{median(vals(k,'stable')):.2f}|{median(vals(k,'hold')):.2f}|{wins}|")
if not partial:
    selected=best()
    oracle='oracle_a0.25'
    c1=[a for a in CAPS if med(a,256)>=50 and med(a,512)>=40]
    c2=abs(med(selected,128)-med(oracle,128))<=15
    c3=med(selected,512,'hold')>=max(60,med('raw',512,'hold'))
    def scale(a):
        return median(c['norm'][0] for c in groups[(primary,12,a,128)].values())
    alphas=['oracle_a'+str(x) for x in (.125,.25,.375,.5)]
    diff=lambda a: abs(scale(a)/scale('periodic')-1)
    matched=['periodic',min(CAPS,key=diff),min(alphas,key=diff)]
    joints=[med(a,128) for a in matched]
    c4=max(joints)-min(joints)<=15 if max(map(diff,matched))<=.1 else 'unmatched'
    families={k[0] for k in groups if k[2]=='oracle_norm56'}
    equal={m:med('oracle_norm56',128,'joint',m) for m in families}
    c5=len(equal)==4 and equal[primary]>=40 and all(v<15 for m,v in equal.items() if m!=primary)
    c6=max(med(a,128) for a in alphas)-med(oracle,128)<=10
    pulse=[med('pulse_'+selected,d,'stable') for d in (1,2,4,8,44)]
    c7=max(pulse[:2])<=10 and pulse==sorted(pulse)
    lines[2:2]=[f'Selected {selected}. C1 passing radii {c1}. C2 {c2}. C3 {c3}. C4 {c4} {matched}. C5 {c5} {equal}. C6 {c6}. C7 {c7} {pulse}.','']
    ranked=sorted(PRIMARY,key=lambda j:(-groups[(primary,12,selected,256)][j['seed']]['joint'],j['seed']))
    diag=ROOT/'continuous_diagnostics.json'
    if not diag.exists():
        torch.set_num_threads(1)
        report={j['seed']:probe(j,int(selected[3:])) for j in (ranked[0],ranked[4])}
        diag.write_text(json.dumps(report,indent=2))
(ROOT/(name+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')
