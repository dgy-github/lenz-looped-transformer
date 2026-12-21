"""Trace whole-sequence retention under the same inference cap as continuous_scale."""
import csv,json
from concurrent.futures import ProcessPoolExecutor
import torch
from continuous_scale import ROOT,PRIMARY,clip,load,target

@torch.no_grad()
def run(info):
    torch.set_num_threads(1)
    m=load(info)
    torch.manual_seed(2026)
    bits=torch.randint(2,(512,12))
    y=bits.cumsum(1)%2
    h=x=m.pre(m.emb(bits))
    out=[]
    ever=torch.zeros(512,dtype=torch.bool)
    for t in range(1,513):
        h=clip(h+m.core(h,x),56)
        p=m.head(m.cn(h)).argmax(-1)
        ok=(p==y).all(1)
        ever |= ok
        if t==16:
            first=ok
            early=ever.clone()
            z=h-h.mean(-1,keepdim=True)
        if t in (12,14,16,20,24,32,44,64,96,128,256,512):
            cos=torch.nn.functional.cosine_similarity(h-h.mean(-1,keepdim=True),z,dim=-1).mean().item() if t>=16 else None
            out.append(dict(model=info['method'],seed=info['seed'],step=t,correct=int(ok.sum()),
                bit_acc=float((p==y).float().mean()),ever=int(ever.sum()),direction_vs16=cos,
                lost_since16=int((first&~ok).sum()) if t>=16 else None,
                early_lost=int((early&~ok).sum()) if t>=16 else None))
    prior=json.loads(target(info,12,'cap56').read_text())
    assert int(ok.sum())==prior['cells']['512']['old']
    print(info['method'],info['seed'],int(early.sum()),int(first.sum()),int(ok.sum()),flush=True)
    return out

if __name__=='__main__':
    jobs=json.loads((ROOT/'v3_ckpts/continuous_train/manifest.json').read_text())+PRIMARY
    with ProcessPoolExecutor(6) as pool:
        rows=sum(pool.map(run,jobs),[])
    with (ROOT/'cap_trajectory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
