"""Select only on RTFS validation accuracy, with a separate Pika safety constraint."""
import json
import numpy as np
from public_gate import coherence
from public_refit import ROOT


def classify(x,m,ok,recipe):
    w,lo,hi,gap = [recipe[k] for k in ('xclip','real','fake','delta')]
    p = w*x+(1-w)*m
    z = np.where(~ok | (abs(x-m)>gap),2,np.where(p<lo,0,np.where(p>hi,1,2)))
    return p,z


def confusion(y,z):
    return [[int(sum((y==a)&(z==b))) for b in range(3)] for a in range(2)]


def main():
    data = np.load(ROOT/'validation.npz')
    x,m,y,ids = (data[k] for k in ('x','m','y','keys'))
    def available(key):
        saved = ROOT/(key+'.json')
        c = json.loads(saved.read_text()) if saved.exists() else coherence(key)
        return c is not None and np.isfinite(c)
    ok = np.array([available(k) for k in ids])
    rt = np.char.startswith(ids,'rtfs_')
    assert rt.sum()==126 and (~rt).sum()==20
    low = np.arange(1,51)/100
    high = np.arange(50,100)/100
    best = None
    for w in np.arange(21)/20:
        p = w*x+(1-w)*m
        for delta in np.arange(1,21)/20:
            have = ok & (abs(x-m)<=delta)
            real = (p<low[:,None]) & have
            fake = (p>high[:,None]) & have
            missed = real[:,~rt].sum(1)
            covered = real[:,rt].sum(1)[:,None]+fake[:,rt].sum(1)
            correct = real[:,rt&(y==0)].sum(1)[:,None]+fake[:,rt&(y==1)].sum(1)
            feasible = (covered>=.7251*rt.sum()) & (missed[:,None]<=.102*(~rt).sum()) & (low[:,None]<high)
            acc = np.divide(correct,np.maximum(covered,1))
            for i,j in zip(*np.where(feasible & (acc==np.max(acc,where=feasible,initial=-1)))):
                # Ties favor coverage, fewer Pika misses, then proximity to original.
                rank = (acc[i,j],covered[i,j],-missed[i],-abs(w-.5)-abs(delta-.55)
                        -abs(low[i]-.2)-abs(high[j]-.5))
                if best is None or rank>best:
                    best = rank
                    recipe = dict(xclip=w,real=low[i],fake=high[j],delta=delta)
    assert best is not None
    for r in [dict(xclip=.5,real=.2,fake=.5,delta=.55),recipe]:
        _,z = classify(x,m,ok,r)
        print(r,confusion(y[rt],z[rt]),confusion(y[~rt],z[~rt]),'missing',sum(~ok&rt),sum(~ok&~rt))
    with (ROOT/'locked.json').open('x') as f:
        json.dump(recipe,f)


if __name__=='__main__':
    main()
