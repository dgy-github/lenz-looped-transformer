from concurrent.futures import ProcessPoolExecutor
import json
import torch
import repeated_evidence as r

OUT=r.ROOT/'v3_ckpts/recovery'
HASH='db39f9047fb1dd7c00c43c9362f22022d42f6dcd9fb77a7eafeb884077d5207a'

def replay(job):
    seed=job[0]['seed']
    path=OUT/f'{seed}.pt'
    ref=json.loads((r.OUT/f'soft56_{seed}_n24.json').read_text())
    if path.exists():
        saved=torch.load(path,weights_only=True)
        assert saved['protocol']==HASH and saved['result']==ref
        return
    trace=[]
    result=r.run(job,trace)
    assert result==ref and len(trace)==4096
    tmp=path.with_suffix('.tmp')
    torch.save(dict(protocol=HASH,result=result,ok=torch.stack(trace,1)),tmp)
    tmp.replace(path)
    print('verified',seed,flush=True)

if __name__=='__main__':
    assert r.sha(r.ROOT/'PREREG_recovery.md')==HASH
    assert r.sha(r.ROOT/'PREREG_repeated_evidence.md')==r.HASH
    jobs=[j for j in r.JOBS if j[1]==24 and j[0]['method']=='soft56']
    assert len(jobs)==10
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(replay,jobs))
    import recovery_report
    recovery_report.report()
