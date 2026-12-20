"""Check the untreated arm against the prior evaluation and summarize paired outcomes."""
import json
from statistics import mean,pstdev
from pathlib import Path
root=Path(__file__).resolve().parent
rows=json.loads((root/'results_late128.json').read_text())
assert len(rows)==40
for row in rows:
    p=Path(row['model']['path'])
    prev=json.loads((root/'v3_ckpts/time_only'/(p.stem+'.delta44.n12.json')).read_text())
    assert row['stats']['raw']['stable']==prev['128']['strict_count'],p
text=['# Late evidence, 44 steps after injection at 128','','40 untreated rates matched the previous evaluation exactly. Each row averages checkpoints, 512 cases each. Percentages use all cases except the common-correct difference (pooled over cases initially correct in both runs). Win counts use joint success.','']
for method in dict.fromkeys(r['model']['method'] for r in rows):
    group=[r for r in rows if r['model']['method']==method]
    for fresh in ([False,True] if method=='randomized_time_only' else [False]):
        if fresh:
            group=[r for r in group if r['model']['seed']<42]
        text.extend([f'## {method} ({len(group)} seeds)','',
           '|Arm|Norm128|Start norm|Old %|Stable % ± SD|Hold %|Joint %|Joint wins|Common delta pp|',
           '|---|---|---|---|---|---|---|---|---|'])
        for k in group[0]['stats']:
            a=[r['stats'][k] for r in group]
            def val(key):
                return mean(x[key] for x in a)
            wins=sum(r['stats'][k]['joint']>r['stats']['raw']['joint'] for r in group)
            delta=(val('common_joint')-val('common_base'))*100/val('common') if val('common') else None
            line=f"|{k}|{val('norm128'):.1f}|{val('norm_start'):.1f}|{val('old')/5.12:.2f}|{val('stable')/5.12:.2f} ± {pstdev(x['stable'] for x in a)/5.12:.2f}|{val('held')/5.12:.2f}|{val('joint')/5.12:.2f}|{wins}|{round(delta,2) if delta is not None else 'NA'}|"
            text.append(line)
        text.append('')
text.extend(['## Per-seed stable switches, primary arm (%)',''])
keys=list(rows[0]['stats'])
text += ['|Seed|'+'|'.join(keys)+'|','|---|'+'---|'*len(keys)]
for r in rows:
    if r['model']['method']=='randomized_time_only':
        text.append('|'+str(r['model']['seed'])+'|'+'|'.join(f"{r['stats'][k]['stable']/5.12:.2f}" for k in keys)+'|')
(root/'LATE128_RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
scale = json.loads((root/'late128_scale.json').read_text())
text.extend(['','## Exploratory one-time scaling after step 128','', '|Seed|Scale|Stable %|Hold %|Joint %|','|---|---|---|---|---|'])
for k in ('0.25','0.5'):
    for v in scale:
        text.append(f"|{v['seed']}|{k}|"+'|'.join(f'{v[k][m]/5.12:.2f}' for m in ('stable','held','joint'))+'|')
    for group in [scale,[v for v in scale if v['seed']<42]]:
        text.append(f"|Mean ({len(group)})|{k}|"+'|'.join(f'{mean(v[k][m] for v in group)/5.12:.2f}' for m in ('stable','held','joint'))+'|')
(root/'LATE128_RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
