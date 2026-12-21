"""Delayed and soft cap follow-up. Re-run to resume."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from run_v3 import Model, set_seed, BATCH
from selective_train import ROOT, SEEDS, digest

from continuous_scale import clip, verify as verify_prior, run as evaluate
OUT = ROOT / "v3_ckpts/cap_schedule"
MODES = ("delayed56","soft56")
PROTOCOL = "a1c368b9d90aa289909b91f13d714bc06f84d0009eac37dd3ec1765fd50871f3"

def verify():
    verify_prior()
    assert digest(ROOT/"PREREG_cap_schedule.md")==PROTOCOL

ALL = (*SEEDS,1,2,3,5,8,13,21)
from time_only_train import schedule as original_schedule


def schedule(seed,mode):
    return original_schedule(seed,"randomized_time_only")


def objective(m, mode, plan, seed, i):
    penalties=[]
    weight = max(0.,min(1.,(i+1-1500)/750))
    def control(v):
        if mode=="soft56":
            penalties.append((v.norm(dim=-1)/56-1).relu().square().mean())
            return v
        if not weight:
            return v
        return clip(v,56) if weight==1 else torch.lerp(v,clip(v,56),weight)
    n,t,change = plan
    torch.manual_seed(seed*10000+i)
    bits = torch.randint(2,(BATCH,n))
    x = m.pre(m.emb(bits))
    h = x
    for _ in range(t):
        h = control(h+m.core(h,x))
    ce_only = False
    if change:
        pos = torch.randint(4,n-4,(BATCH,))
        other = bits.clone()
        other[torch.arange(BATCH),pos] ^= 1
        alt = m.pre(m.emb(other))
        dur = torch.tensor([2,4,8,24,24])[torch.randint(5,(BATCH,))]
        target = torch.where((dur==24)[:,None],other,bits)
        states = []
        for j in range(24):
            anchor = torch.where((dur>j)[:,None,None],alt,x)
            h = control(h+(m.core(h,anchor)+.5*torch.randn_like(h)))
            if j>=20:
                states.append(m.cn(h))
        z = states[-1]
    else:
        z = m.cn(h)
        target = bits
        states = []
        for _ in range(4):
            h = control(h+(m.core(h,x)+.5*torch.randn_like(h)))
            states.append(m.cn(h))
    loss = F.cross_entropy(m.head(z).flatten(0,1),(target.cumsum(1)%2).flatten())
    if not ce_only:
        loss = loss+.5*sum(F.mse_loss(v,z.detach()) for v in states)/4
    return loss + .1*torch.stack(penalties).mean() if penalties else loss


def train(job):
    verify()
    mode,seed = job
    torch.set_num_threads(1)
    tag = f'{mode}_{seed}'
    path = OUT/(tag+'.pt')
    resume = path.with_suffix('.resume')
    meta = path.with_suffix('.json')
    if meta.exists():
        info = json.loads(meta.read_text())
        assert info['protocol']==PROTOCOL and digest(path)==info['sha256']
        return info
    set_seed(seed)
    m = Model('baseline',None)
    opt = torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,3000,eta_min=.0002)
    start = tokens = 0
    if resume.exists():
        state = torch.load(resume,weights_only=True)
        assert state['protocol']==PROTOCOL
        m.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['sched'])
        start,tokens = state['step'],state['tokens']
        print("Resuming",tag,start,flush=True)
    for i,plan in enumerate(schedule(seed,mode)):
        if i<start:
            continue
        opt.zero_grad()
        loss = objective(m,mode,plan,seed,i)
        if not torch.isfinite(loss):
            raise ValueError(tag)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        sched.step()
        n,t,change = plan
        tokens += BATCH*n*(t+(24 if change else 4))
        if (i+1)%100==0 or i==9:
            tmp = path.with_suffix('.tmp')
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                            step=i+1,tokens=tokens,protocol=PROTOCOL),tmp)
            tmp.replace(resume)
            print(tag,i+1,loss.item(),flush=True)
    torch.save(m.state_dict(),path)
    info = dict(seed=seed,method=mode,threads=1,steps=3000,token_steps=tokens,
                torch=torch.__version__,protocol=PROTOCOL,sha256=digest(path),path=path.relative_to(ROOT).as_posix())
    meta.write_text(json.dumps(info,indent=2))
    return info




def train_and_eval(job):
    info=train(job)
    for n in (12,24):
        evaluate((info,n,"cap56"))
    return info

if __name__=="__main__":
    verify()
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    if "--smoke" in sys.argv:
        from time_only_train import objective as original
        for change in (False,True):
            m=Model("baseline",None)
            plan=(12,14,change)
            a=objective(m,MODES[0],plan,42,0)
            b=original(m,"randomized_time_only",plan,42,0)
            assert torch.equal(a,b)
            for mode in MODES:
                for i in (1800,2500):
                    loss=objective(m,mode,plan,42,i)
                    loss.backward()
                    assert torch.isfinite(loss)
        print("Schedule and gradient smoke passed",flush=True)
    else:
        with ProcessPoolExecutor(6) as pool:
            rows=list(pool.map(train_and_eval,[(m,s) for s in ALL for m in MODES]))
        (OUT/"manifest.json").write_text(json.dumps(rows,indent=2))
