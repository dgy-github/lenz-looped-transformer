"""CPU logistic probes, train-only normalization, disjoint sequence groups."""
import torch

def predict(x,y,test):
    mu=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(1e-6)
    def design(z):
        return torch.cat([(z-mu)/sd,torch.ones(len(z),1)],1).double()
    X=design(x)
    w=torch.zeros(X.size(1),dtype=torch.double)
    ridge=torch.eye(len(w),dtype=torch.double)
    ridge[-1,-1]=1e-6
    for _ in range(40):
        logit=X@w
        p=logit.sigmoid()
        h=X.T@((p*(1-p))[:,None]*X)+ridge
        grad=X.T@(p-y.double())+ridge@w
        delta=torch.linalg.solve(h,grad)
        if delta.abs().max()<1e-7:
            break
        def loss(z):
            return torch.nn.functional.binary_cross_entropy_with_logits(X@z,y.double(),reduction='sum')+.5*z@ridge@z
        a=1.
        old=loss(w)
        while a>1e-6 and loss(w-a*delta)>old:
            a*=.5
        w-=a*delta
    return design(test)@w

def auc(y,z):
    if not len(y) or y.min()==y.max():
        return None
    _,inv,count=torch.unique(z,sorted=True,return_inverse=True,return_counts=True)
    ranks=(count.cumsum(0)-(count-1)*.5)[inv]
    k=int(y.sum())
    return float((ranks[y.bool()].sum()-k*(k+1)/2)/(k*(len(y)-k)))

def probe(d,idx,c,reset,mask):
    # Same original anchor can occur only once within each provenance.
    ids=reset['idx'][mask]
    assert torch.equal(ids,idx)
    target=d['yb' if c else 'y'][ids]
    keys=d['b' if c else 'a'][ids]
    _,group=torch.unique(keys,dim=0,return_inverse=True)
    order=torch.randperm(int(group.max())+1,generator=torch.Generator().manual_seed(2026))
    folds=order[group]%5
    wrong=d['h'][ids]
    correct=reset['correct'][mask]
    valid=reset['onset'][mask]>0
    lines=[]
    for pos in range(4,d['n']):
        eligible=(d['i'][ids]<=pos)&valid
        y=target[:,pos]
        scores=[torch.full((len(ids),),float('nan'),dtype=torch.double) for _ in range(2)]
        for k in range(5):
            train=eligible&(folds!=k)
            test=eligible&(folds==k)
            if not test.any() or y[train].unique().numel()!=2:
                continue
            for z,h in zip(scores,(wrong,correct)):
                z[test]=predict(h[train,pos],y[train],h[test,pos])
        keep=torch.isfinite(scores[0])&torch.isfinite(scores[1])
        if keep.any():
            row=dict(position=pos,count=int(keep.sum()),eligible=int(eligible.sum()))
            for label,z in zip(('wrong','correct'),scores):
                row[label]=float(((z[keep]>=0)==y[keep]).double().mean())
                row[label+'_auc']=auc(y[keep],z[keep])
            lines.append(row)
    def avg(k):
        v=[r[k] for r in lines if r[k] is not None]
        return sum(v)/len(v) if v else None
    return dict(positions=lines,matched=int(valid.sum()),**{k:avg(k) for k in ('wrong','correct','wrong_auc','correct_auc')})
