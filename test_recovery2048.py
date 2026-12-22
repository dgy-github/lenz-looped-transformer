"""Synthetic tests only. Never creates scientific results in the workspace."""
import tempfile,json,torch
from pathlib import Path
import recovery2048_report as report
from error_forks import score
from recovery2048 import save
import xml.etree.ElementTree as ET

def test():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    tape=torch.zeros(5,256,dtype=torch.bool)
    tape[0,:8]=1
    tape[1,120:128]=1
    tape[2,121:129]=1
    tape[3,:136]=1
    tape[4,:]=1
    t,a=score(tape)
    assert t.tolist()==[1,121,-1,1,1] and a.tolist()==[1,1,0,0,0]
    assert report.timeq(torch.tensor([9.,float('inf')]))==9
    assert report.timeq(torch.tensor([9.,float('inf'),float('inf')]))==float('inf')
    with tempfile.TemporaryDirectory() as td:
        p=report.OUT=report.ROOT=Path(td)
        report.JOBS=[(12,dict(seed=1))]
        report.path=lambda job:p/'spec.pt'
        report.armfile=lambda job,c,a:p/f'{c}_{a}.pt'
        for name,obj in [('audit',[]),('gate',{})]:
            (p/(name+'.json')).write_text(json.dumps(obj))
        k=48
        ids=torch.arange(k)
        x=torch.randint(2,(k,12))
        y=x.cumsum(1)%2
        h=torch.randn(k,12,8)
        d=dict(n=12,src=ids*0+56,idx=ids,exclude=ids<1,a=x,b=1-x,h=h,y=y,yb=1-y,
            step=ids*0+128,visited=[56],sigma10=ids*0,i=ids*0+4,rotation_seed=ids)
        save(d,p/'spec.pt')
        for c in [0,1]:
            mask=ids>=c
            for a in report.ARMS+report.MECH:
                success=ids<(k if a in ('cap56','reset_cap56') else 12)
                ok=success[:,None].expand(k,256)
                t,r=score(ok)
                results=dict(digest='mock',idx=ids,ok=ok,norm=torch.ones(k,32,2),onset=t,again=r,
                             correct=h,safe=ids*0+1,damage=ids*0,start=ids.float())
                save({key:v[mask] if torch.is_tensor(v) else v for key,v in results.items()},report.armfile(None,c,a))
        selected=report.adjudicate()
        assert selected=={(12,56,0),(12,56,1)}
        report.deliver(selected)
        ET.parse(p/'RECOVERY_NORMS_n12.svg')
        assert json.loads((p/'results_error_recovery.json').read_text())['decisions']['12 / drift56 / self']['E6']=='pass'
        print('synthetic checks passed')

if __name__=='__main__':
    test()
