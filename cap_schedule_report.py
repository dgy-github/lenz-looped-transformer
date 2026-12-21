from cap_schedule import OUT,ROOT,ALL,MODES,verify
from cap_trajectory import run
from continuous_scale import target
from concurrent.futures import ProcessPoolExecutor
from statistics import median,pstdev
import json,csv

if __name__=='__main__':
    verify()
    jobs=json.loads((OUT/'manifest.json').read_text())
    assert len(jobs)==20
    with ProcessPoolExecutor(5) as pool:
        trajectories=sum(pool.map(run,jobs),[])
    with (ROOT/'cap_schedule_trajectory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=trajectories[0])
        w.writeheader()
        w.writerows(trajectories)
    with (ROOT/'cap_trajectory.csv').open() as f:
        trajectories.extend(csv.DictReader(f))
    early={(a['model'],int(a['seed'])):int(a['correct']) for a in trajectories if int(a['step'])==16}
    lines=['# Training schedule comparison','', '512 cases per seed. All models evaluated under cap 56.','']
    for n in [12,24]:
        lines+=[f'## Length {n}','','|Arm|Step|Joint median %|SD|Wins vs always|Wins vs inference only|','|---|---|---|---|---|---|']
        for t in [128,256,512]:
            groups=[]
            for m in ('trained_cap56','randomized_time_only',*MODES):
                vals=[]
                for s in ALL:
                    row=json.loads(target(dict(method=m,seed=s),n,'cap56').read_text())
                    vals.append(row['cells'][str(t)]['joint']/5.12)
                groups.append(vals)
                wins=[sum(x>y for x,y in zip(vals,g)) for g in groups[:2]]
                lines.append(f'|{m}|{t}|{median(vals):.2f}|{pstdev(vals):.2f}|{wins[0]}|{wins[1] if len(wins)>1 else "-"}|')
        lines.append('')
    lines+=['## Early accuracy, length 12','','|Model|Seed|Correct at 16|Correct at 512|','|---|---|---|---|']
    for a in trajectories:
        if int(a['step'])==512:
            m,s=a['model'],int(a['seed'])
            lines.append(f"|{m}|{s}|{early[m,s]}|{a['correct']}|")
    (ROOT/'CAP_SCHEDULE_RESULTS.md').write_text('\n'.join(lines)+'\n')
