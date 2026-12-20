import torch,json
from time_only_train import ROOT,Model,digest
torch.set_num_threads(1)
with torch.no_grad():
 for seed in [42,123,777]:
    p=ROOT/f'v3_ckpts/randomized/randomized_time_only_{seed}.pt'
    assert digest(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
    m=Model('baseline',None)
    m.load_state_dict(torch.load(p,weights_only=True))
    m.eval()
    torch.manual_seed(2026)
    a=torch.randint(2,(512,24))
    i=torch.randint(4,20,(512,))
    b=a.clone()
    b[torch.arange(512),i]^=1
    x=m.pre(m.emb(a))
    z=m.pre(m.emb(b))
    h=x
    for t in range(1,129):
        h=h+m.core(h,x)
        if t not in [32,52,64,96,128]:continue
        v=h
        history=[]
        for j in range(44):
            v=v+m.core(v,z)
            history.append(m.head(m.cn(v)).argmax(-1)==b.cumsum(1)%2)
        def score(k):
            return int((((torch.stack(history[k-8:k]))|(torch.arange(24)[None,:]<i[:,None])).all(0).all(1)&history[k-1].all(1)).sum())
        print(seed,t,score(32),score(44),flush=True)
