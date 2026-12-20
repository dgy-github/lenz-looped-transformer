from continuous_scale import ROOT, Model, sha as digest, clip, torch

@torch.no_grad()
def probe(info,radius):
    path = ROOT/info['path']
    assert digest(path)==info['sha256']
    m = Model('baseline',None)
    m.load_state_dict(torch.load(path,weights_only=True))
    m.eval()
    torch.manual_seed(2026)
    bits = torch.randint(2,(512,12))
    y = bits.cumsum(1)%2
    suffix = torch.arange(12)[None,:]>=torch.randint(4,8,(512,1))
    x = m.pre(m.emb(bits))
    h = x
    out = {}
    def pred(v):
        return m.head(m.cn(v)).argmax(-1)
    for t in range(1,513):
        h = clip(h+m.core(h,x),radius)
        if t not in (128,256,512):
            continue
        keep = (pred(h)==y).all(1)
        if not keep.any():
            out[t] = None
            continue
        z = h[keep]
        noise = torch.randn_like(z)
        rec = {}
        for s in (0,.1,.25,.5,1,1.5,2,3):
            v = z+s*noise
            for _ in range(44):
                v = clip(v+m.core(v,x[keep]),radius)
            rec[s] = float(((pred(v)==y[keep])|~suffix[keep]).all(1).float().mean())
        rates = list(rec.values())
        a = out[t] = dict(count=len(z), recovery=rec,
            plateau=abs(rec[0]-rec[.25])<=.05 and any(p-q>=.3 for p,q in zip(rates[1:],rates[2:])))
        z = z[:16]
        anchor = x[keep][:16]
        a['relative_update'] = float(((clip(z+m.core(z,anchor),radius)-z).flatten(1).norm(dim=1)/z.flatten(1).norm(dim=1)).mean())
        for centered in (False,True):
            def project(v):
                return v-v.mean(-1,keepdim=True) if centered else v
            def fn(v):
                w = z+project(v-z)
                return project(clip(w+m.core(w,anchor),radius))
            def unit(v):
                return v/v.flatten(1).norm(dim=1).clamp_min(1e-12)[:,None,None]
            v = unit(project(torch.randn_like(z)))
            for _ in range(12):
                jv = torch.autograd.functional.jvp(fn,z,v)[1]
                v = unit(torch.autograd.functional.vjp(fn,z,jv)[1])
            a['centered' if centered else 'raw'] = torch.autograd.functional.jvp(fn,z,v)[1].flatten(1).norm(dim=1).tolist()
    return out
