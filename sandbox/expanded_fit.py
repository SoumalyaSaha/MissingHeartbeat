"""Public-only training and selection. No final-holdout access."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from public_data import records, NFI, RT
from public_refit import ROOT as PREVIOUS
from public_gate import read, coherence, models
from public_sweep import classify, confusion
from rescue_fit import scores

ROOT = PREVIOUS.parent/'public_v3'


def dataset():
    train,val,nfi = [],[],[]
    for fold,src,key,y,*_ in records():
        if src=='rtfs' and fold=='test':
            continue
        count,x = read(key,NFI if src=='nfi' else RT)
        assert count
        c = None
        if fold=='val' or src=='nfi':
            p = PREVIOUS/(key+'.json')
            c = json.loads(p.read_text()) if p.exists() else coherence(key)
        row = (key,y,x,c)
        if src=='nfi':
            nfi.append(row)
        elif fold!='test':
            (train if fold=='train' else val).append(row)
    for fold,n,target in [('train',400,train),('val',150,val)]:
        for i in range(n):
            for y in (0,1):
                key = f'{fold}_{i}_{y}'
                c = json.loads((ROOT/(key+'.json')).read_text())
                count,x = read(key,ROOT)
                if count or fold=='val':
                    target.append((key,y,x,c))
    print('train',len(train),'positive',sum(r[1] for r in train),'validation',len(val))
    return train,val,nfi


def fit(train,save=False):
    y = np.array([r[1] for r in train])
    groups = [np.where(y==i)[0] for i in (0,1)]
    n = max(map(len,groups))
    rng = np.random.default_rng(42)
    idx = rng.permutation(np.concatenate([np.r_[g,rng.choice(g,n-len(g))] for g in groups]))
    params = []
    for i,head in enumerate(models()):
        a = np.vstack([r[2][i] for r in train])
        head.fit(a[idx],y[idx])
        scale,m = head
        d = dict(mean=scale.mean_,scale=scale.scale_)
        if i==0:
            d.update(W=m.coef_.T,b=m.intercept_)
        else:
            d.update(W=m.coefs_[0],b=m.intercepts_[0],W2=m.coefs_[1],b2=m.intercepts_[1])
        np.testing.assert_allclose(scores(d,a),head.predict_proba(a)[:,1],atol=1e-9)
        if save:
            np.savez(ROOT/('moon.npz' if i else 'xclip.npz'),**d)
        params.append(d)
    return params


def predict(params,rows):
    result = np.full((2,len(rows)),.5)
    ids = [i for i,r in enumerate(rows) if r[2] is not None]
    for i,d in enumerate(params):
        result[i,ids] = scores(d,np.vstack([rows[j][2][i] for j in ids]))
    ok = np.array([r[2] is not None and r[3] is not None and np.isfinite(r[3]) for r in rows])
    return result[0],result[1],ok,np.array([r[1] for r in rows])


def sweep(val,logo):
    x,m,ok,y = val
    a,b,avail,_ = logo
    candidates = []
    for w in np.arange(20,81,5)/100:
        p = w*x+(1-w)*m
        g = w*a+(1-w)*b
        for delta in np.arange(30,81,5)/100:
            have = ok & (abs(x-m)<=delta)
            can = avail & (abs(a-b)<=delta)
            for lo in np.arange(10,46,5)/100:
                missed = int(sum(can & (g<lo)))
                real = have & (p<lo)
                for hi in np.arange(50,81,5)/100:
                    fake = have & (p>hi)
                    covered = int(np.sum(real|fake))
                    correct = int(np.sum((real & (y==0))|(fake & (y==1))))
                    rank = (correct/max(1,covered),covered,-missed,
                            -abs(w-.5)-abs(delta-.55)-abs(lo-.2)-abs(hi-.5))
                    candidates.append((rank,dict(xclip=w,real=lo,fake=hi,delta=delta)))
    eligible = [r for r in candidates if r[0][1]>=.75*len(y) and -r[0][2]<=.102*len(a)]
    print('feasible',len(eligible),'of',len(candidates))
    if not eligible:
        front = []
        for rank,recipe in sorted(candidates,key=lambda r:r[0],reverse=True):
            if not any(c>=rank[1] and m>=rank[2] for c,m in front):
                front.append(rank[1:3])
                print('frontier',rank,recipe)
        return None
    return max(eligible,key=lambda r:r[0])[1]


def main():
    assert not (ROOT/'locked.json').exists()
    rt,val,nfi = dataset()
    assert len(val)==426 and len(nfi)==127
    gens = json.loads((NFI/'index.json').read_text())
    gen = lambda r: gens[int(r[0])].split('/')[1]
    parts,groups = [],[]
    for g in sorted(set(map(gen,nfi))):
        held = [r for r in nfi if gen(r)==g]
        train = rt+[r for r in nfi if gen(r)!=g]
        assert not {r[0] for r in train}&{r[0] for r in held}
        parts.append(predict(fit(train),held))
        groups.extend([g]*len(held))
        print('excluded',g,'train',len(train),'held',len(held))
    logo = tuple(np.concatenate(v) for v in zip(*parts))
    groups = np.array(groups)
    dev = predict(fit(rt+nfi,True),val)
    for name,(x,m,ok,y),ids in [('logo',logo,groups),('validation',dev,[r[0] for r in val])]:
        np.savez(ROOT/(name+'.npz'),x=x,m=m,ok=ok,y=y,ids=ids)
    recipe = sweep(dev,logo)
    if recipe is None:
        return
    print('selected',recipe)
    x,m,ok,y = dev
    p,z = classify(x,m,ok,recipe)
    print('validation',confusion(y,z),'AUC',roc_auc_score(y,p))
    split = json.loads((ROOT/'stratified.json').read_text())
    for g in ('inswapper','uniface'):
        mask = np.array([g in key if key.startswith('rtfs_') else
                         split['val'][int(key.split('_')[1])][2].startswith(g+'/')
                         for key,*_ in val])
        print('validation generator (legacy fakes and added pairs)',g,confusion(y[mask],z[mask]))
        new = mask & np.array([r[0].startswith('val_') for r in val])
        print('paired only',g,confusion(y[new],z[new]))
    print('legacy unpaired controls',confusion(y[:126][y[:126]==0],z[:126][y[:126]==0]))
    _,dec = classify(*logo[:3],recipe)
    counts = {}
    for g in sorted(set(groups)):
        counts[g] = np.bincount(dec[groups==g],minlength=3).tolist()
        print(g,counts[g])
    print('NFI REAL FAKE LOW',np.bincount(dec,minlength=3))
    assert np.mean(dec==0)<=.102 and np.mean(z!=2)>=.75
    with (ROOT/'locked.json').open('x') as f:
        json.dump(recipe,f)
    (ROOT/'nfi_pass.json').write_text(json.dumps(counts))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
