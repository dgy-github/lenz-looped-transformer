from concurrent.futures import ProcessPoolExecutor
import torch
from error_forks import JOBS,check,path_for,sha,dest,fork,OUT
from error_recovery import ROOT,HASH

PROTOCOL='46aa512ceba824721feae47c0fc118b965fb2cd1b17db4932cd9d773a91d772d'
PAIRS={'s25_cap56':(.25,56),'s25_cap40':(.25,40),'s50_cap56':(.5,56),'s125_cap56':(.125,56)}
REFS=['cap56','cap40','oracle_rescale']

def verify():
    check()
    assert sha(ROOT/'PREREG_recovery_combo.md')==PROTOCOL
    for info,n in JOBS:
        p=path_for(info,n)
        data=torch.load(p,weights_only=True)
        assert data['info']==info and data['protocol']==HASH and data['n']==n
        digest=sha(p)
        for c in (0,1):
            for arm in REFS:
                row=torch.load(dest(p,c,arm),weights_only=True)
                assert row['digest']==digest and row['arm']==arm and row['condition']==c
                assert len(row['onset'])==len(data['ids'])
    print('20 pools and 120 controls verified',flush=True)

def run(job):
    fork(job,(*PAIRS[job[-1]],PROTOCOL))

if __name__=='__main__':
    verify()
    tasks=[(*job,c,a) for c in (0,1) for a in PAIRS for job in JOBS]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,tasks))
    from recovery_combo_report import report
    report()
