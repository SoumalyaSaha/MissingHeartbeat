"""Single fixed public fit. No test embeddings are opened."""
from public_gate import read, records, RT, NFI, OUT, np, models, threadpool_limits, roc_auc_score
from rescue_fit import scores

ROOT = OUT.parent/'public_v2'


def run():
    ROOT.mkdir(exist_ok=False)
    train, val = [[r for r in records() if r[0]==fold] for fold in ('train','val')]
    assert (len(train),len(val))==(626,146)
    features = {r[2]:read(r[2], RT if r[1]=='rtfs' else NFI) for r in train+val}
    heads = models()
    y = np.array([r[3] for r in train])
    groups = [np.where(y==i)[0] for i in (0,1)]
    n = max(map(len,groups))
    rng = np.random.default_rng(42)
    idx = rng.permutation(np.concatenate([np.r_[g,rng.choice(g,n-len(g))] for g in groups]))
    parts = []
    for i,head in enumerate(heads):
        a = np.vstack([features[r[2]][1][i] for r in train])
        head.fit(a[idx],y[idx])
        scale,m = head
        params = dict(mean=scale.mean_,scale=scale.scale_)
        if i==0:
            params.update(W=m.coef_.T,b=m.intercept_)
        else:
            params.update(W=m.coefs_[0],b=m.intercepts_[0],W2=m.coefs_[1],b2=m.intercepts_[1])
        file = ROOT/('moon.npz' if i else 'xclip.npz')
        np.savez(file,**params)
        x = np.vstack([features[r[2]][1][i] for r in val])
        p = scores(np.load(file),x)
        np.testing.assert_allclose(p,head.predict_proba(x)[:,1],atol=1e-10)
        parts.append(p)
    target = np.array([r[3] for r in val])
    auc = roc_auc_score(target,np.mean(parts,axis=0))
    print('validation AUC',auc)
    assert abs(auc-.9582101320717524)<1e-12
    np.savez(ROOT/'validation.npz',keys=[r[2] for r in val],y=target,x=parts[0],m=parts[1])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
