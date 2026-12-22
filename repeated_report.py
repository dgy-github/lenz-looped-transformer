"""Report fully populated 10-seed groups. Use --partial while workers run."""
from pathlib import Path
import csv,json,sys
from statistics import mean,median,pstdev
from collections import defaultdict
root=Path(__file__).resolve().parent
folder=root/'v3_ckpts/repeated'
partial='--partial' in sys.argv
stem='REPEATED_INTERIM' if partial else 'REPEATED_RESULTS'
groups=defaultdict(dict)
for path in sorted(folder.glob('*.early'))+sorted(folder.glob('*.json')):
    row=json.loads(path.read_text())
    groups[row['arm'],row['n']][row['model']['seed']]=row
if not partial:
    assert len(groups)==7 and all(len(g)==10 and all('4096' in r for r in g.values()) for g in groups.values())
lines=['# Repeated evidence without hidden-state reset','',
       'Percentages are medians over ten seeds. Joint flip requires correctness immediately before the flip and throughout the final eight steps of the 44-step response window. Complete covers all slots, waiting periods and warmup steps 57–64.','',
       '|Arm|Length|Step|Stable switch|Joint flip|Hold|Complete|Endpoint|Joint mean ± SD|',
       '|---|---|---|---|---|---|---|---|---|']
flat=[]
notes=[]
for (arm,n),g in sorted(groups.items()):
    for t in ('1024','4096','last15'):
        cells=[(seed,r[t]) for seed,r in g.items() if t in r]
        for seed,c in cells:
            flat.append(dict(arm=arm,length=n,seed=seed,window=t,**c))
        if len(cells)!=10 or t=='last15':
            continue
        def vec(key):
            return [c[key]*100 for _,c in cells]
        v=vec('joint')
        data='|'.join(f'{median(vec(k)):.2f}' for k in ('switch','joint','hold','complete','endpoint'))
        lines.append(f'|{arm}|{n}|{t}|{data}|{mean(v):.2f} ± {pstdev(v):.2f}|')
        if arm=='soft56' and t=='4096':
            m1=all(median(r[w][k] for r in g.values())>=.9 for w in ('1024','4096') for k in ('joint','hold'))
            drop=median(r['1024']['joint']-r['last15']['joint'] for r in g.values())
            last=median(r['last15']['joint'] for r in g.values())
            notes.append(f'- n={n}. M1 {m1}, M2 {drop<=.05 and last>=.90} (median change {-100*drop:+.2f} pp, last window {100*last:.2f}%), M3 {median(vec("complete"))>=50}.')
            for ctrl in ('delayed56','randomized_time_only'):
                other=groups.get((ctrl,n),{})
                if len(other)==10 and all('4096' in r for r in other.values()):
                    d=[r['4096']['joint']-other[s]['4096']['joint'] for s,r in g.items()]
                    notes.append(f'- M4 vs {ctrl}, n={n}. Wins {sum(x>0 for x in d)}, ties {d.count(0)}, losses {sum(x<0 for x in d)}. Median paired gain {100*median(d):+.2f} pp.')
if flat:
    with (root/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
(root/(stem+'.md')).write_text('\n'.join(lines+['']+notes)+'\n',encoding='utf8')
