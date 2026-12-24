from itertools import combinations
from collections import defaultdict
import torch,sys
from subspace_forks import ROOT,JOBS,path,sha,read,armfile,target,ARMS,H,score
from recovery2048_report import table,iq,ratio,fmt,med

def report(partial=False):
    torch.set_num_threads(1)
    rows=[]; pairs=[]; counts=[]; checks=[]
    groups=defaultdict(list)
    for job in JOBS:
        n,info=job
        d=read(path(job))
        digest=sha(path(job))
        for c in (0,1):
            if not all(target(job,c,a).exists() for a in ARMS):
                assert partial
                continue
            data={a:read(target(job,c,a)) for a in ARMS}
            ids=data['full']['idx']
            valid=(~d['exclude']).nonzero().flatten() if c else torch.arange(len(d['idx']))
            assert torch.equal(ids,valid)
            for a,r in data.items():
                assert r['protocol']==H and r['digest']==digest and r['arm']==a and r['c']==c
                assert torch.equal(r['idx'],ids) and torch.equal(r['safe'],data['full']['safe'])
                assert all(torch.equal(x,y) for x,y in zip(score(r['ok']),(r['onset'],r['again'])))
            old=armfile(job,c,'reset_cap56')
            if old.exists():
                ref=read(old)
                assert ref['digest']==digest
                ix=torch.searchsorted(ids,ref['idx'])
                assert torch.equal(ids[ix],ref['idx'])
                r=data['reset']
                checks.append(dict(n=n,seed=info['seed'],condition=c,total=len(ix),
                    different_steps=int((r['ok'][ix]!=ref['ok']).sum()),
                    different_recovery=int(((r['onset'][ix]>0)!=(ref['onset']>0)).sum()),
                    different_relapse=int((r['again'][ix]!=ref['again']).sum()),
                    different_damage=int(((r['safe']-r['intact'])[ix]!=ref['damage']).sum())))
            for s,label in [(56,'drift56'),(80,'drift80'),(0,'noise')]:
                mask=d['src'][ids]==s
                safe=data['full']['safe'][mask]
                keep=safe>0
                count=int(keep.sum())
                meta=dict(n=n,condition='new' if c else 'self',source=label,seed=info['seed'])
                counts.append(dict(**meta,total=len(safe),with_prefix=count,safe_tokens=int(safe.sum())))
                if not len(safe):
                    continue
                outcomes={}
                for a,r in data.items():
                    recovered=r['onset'][mask]>0
                    durable=recovered&~r['again'][mask]
                    intact=r['intact'][mask]==safe
                    joint=(durable&intact)[keep]
                    outcomes[a]=joint
                    def rate(k):
                        return ratio(int(r[k][mask].sum()),int(safe.sum()))
                    row=dict(**meta,arm=a,total=len(safe),with_prefix=count,safe_tokens=int(safe.sum()),
                        recovered=int(recovered.sum()),durable_count=int(durable.sum()),joint_count=int(joint.sum()),
                        recovery=float(recovered.double().mean()),relapse=ratio(int(r['again'][mask].sum()),int(recovered.sum())),
                        durable=float(durable.double().mean()),prefix=rate('intact'),immediate=rate('immediate'),
                        endpoint=rate('final'),whole=ratio(int(intact[keep].sum()),count),
                        joint=ratio(int(joint.sum()),count),change=float(r['delta'][mask].mean()))
                    rows.append(row)
                    groups[n,meta['condition'],label,a].append(row)
                for a,b in combinations(ARMS,2):
                    x,y=outcomes[a],outcomes[b]
                    pairs.append(dict(**meta,left=a,right=b,wins=int((x&~y).sum()),ties=int((x==y).sum()),
                                      losses=int((y&~x).sum()),gain=ratio(int(x.sum()-y.sum()),count)))
    stem='SUBSPACE_INTERIM' if partial else 'SUBSPACE_RESULTS'
    for tag,v in [('',rows),('_pairs',pairs),('_counts',counts),('_checks',checks)]:
        table(ROOT/(stem+tag+'.csv'),v)
    lines=['# Matched subspace forks'+(' (interim)' if partial else ''),'',
        'Seed medians [Q1, Q3]. Joint requires durable suffix recovery and no loss of any initially correct prefix token over updates 1 through 128. Prefix is token survival over those updates. Immediate includes only the fork intervention. Endpoint is step 128. Change is mean token displacement.',
        'All arms use cap56. The two head rows define a raw-state coordinate basis before LayerNorm. Prefix accuracy is a behavioral measure. Different amounts of state energy are removed.',
        'Only seeds with eligible cases contribute. See counts for empty strata and conditional denominators.',
        f"Archived reset overlap {sum(v['total'] for v in checks)} states. Differing suffix steps {sum(v['different_steps'] for v in checks)}, recovery events {sum(v['different_recovery'] for v in checks)}, relapses {sum(v['different_relapse'] for v in checks)}, prefix damage counts {sum(v['different_damage'] for v in checks)}.",
        '', '|n|Condition|Source|Arm|Seeds|Joint|Recovery|Relapse|Durable|Prefix|Whole prefix|Immediate|Endpoint|Change|','|---'*14+'|']
    for k,g in groups.items():
        cells=list(map(str,k))+[str(len(g))]
        cells.extend(iq([r[m] for r in g],m!='change') for m in ('joint','recovery','relapse','durable','prefix','whole','immediate','endpoint','change'))
        lines.append('|'+'|'.join(cells)+'|')
    lines+=['','## Paired joint differences','','|n|Condition|Source|Left|Right|Left minus right|Seed wins/ties/losses|','|---'*7+'|']
    pg=defaultdict(list)
    for r in pairs:
        if r['gain'] is not None:
            pg[tuple(r[k] for k in ('n','condition','source','left','right'))].append(r['gain'])
    for k,v in pg.items():
        lines.append('|'+'|'.join(list(map(str,k))+[iq(v),f'{sum(x>0 for x in v)}/{sum(x==0 for x in v)}/{sum(x<0 for x in v)}'])+'|')
    (ROOT/(stem+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(stem,len(rows),flush=True)

if __name__=='__main__':
    report('--partial' in sys.argv)
