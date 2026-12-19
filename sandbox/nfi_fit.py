"""Fixed heads and cutoff. No selection on the six held generators."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from transfer import matrix, models
from celeb import WORK, combined
from rescue_fit import scores

root = Path("sandbox/cache/nfi")
df = Path("D:/dfdc_subset")
cut = json.loads(Path("models/appearance/recipe.json").read_text())["threshold"]
base = np.load(root/"baseline.npy")
names = np.array([s.split('/')[1] for s in json.loads((root/"index.json").read_text())])
valid = np.array([bool(np.load(root/f"{i}.npz")["count"]) for i in range(len(names))])
rows = combined()
train = [r for r in rows if r["split"]=="train"]
extra = [r for r in json.loads((df/"part01.json").read_text()) if r["split"]=="train" and r["clips"]]
val = [r for r in rows if r["split"]=="val"]
sample = json.loads((df/"sample.json").read_text())
demo = [f"{k}_{i}" for k in ("real","source_fake") for i in range(1,6)]
labels = lambda rows: np.array([int(r["label"]) for r in rows])
original = [np.vstack(z) for z in zip(matrix(train,WORK), matrix(extra,df))]
synthetic = matrix([dict(video_id=str(i)) for i in np.where(valid)[0]],root)
pool = [i for i,r in enumerate(train) if r["video_id"].startswith("cdf_") and not int(r["label"])]
assert len(pool) >= valid.sum()


def fit(mask):
    rng = np.random.default_rng(42)
    add = rng.choice(pool, mask.sum(), replace=False)
    y = np.r_[labels(train+extra), np.zeros(len(add)), np.ones(len(add))]
    groups = [np.where(y==c)[0] for c in (0,1)]
    size = max(map(len, groups))
    idx = rng.permutation(np.concatenate([np.r_[g,rng.choice(g,size-len(g))] for g in groups]))
    heads = models()
    for model,x,z in zip(heads,original,synthetic):
        model.fit(np.vstack([x,x[add],z[mask]])[idx],y[idx])
    return heads


def counts(p):
    return [int((p>cut+.1).sum()),int((abs(p-cut)<=.1).sum()),int((p<cut-.1).sum())]


def predict(heads, x):
    return sum(m.predict_proba(a)[:,1] for m,a in zip(heads,x))/2


def run():
    out = {}
    hold = np.full(len(names),.5)
    for g in sorted(set(names)):
        sel = names==g
        test = sel[valid]
        heads = fit(~test)
        hold[sel & valid] = predict(heads,[x[test] for x in synthetic])
        out[g] = [counts(p[sel]) for p in (base,hold)]
        print(g,out[g])
    out["total"] = [counts(p) for p in (base,hold)]
    heads = fit(valid[valid])
    def compare(x):
        old = sum(scores(np.load(f"models/appearance/{k}.npz"),a)
                  for k,a in zip(("xclip","moon"),x))/2
        return np.array([old,predict(heads,x)])
    for key,data,folder in [("combined",val,WORK),("sample",sample,df)]:
        p = compare(matrix(data,folder))
        y = labels(data)
        out[key] = [roc_auc_score(y,q) for q in p]
        if key=="combined":
            c = np.array([r["video_id"].startswith("cdf_") for r in data])
            for k,m in [("celeb",c),("ff_rtfs",~c)]:
                out[k] = [roc_auc_score(y[m],q[m]) for q in p]
    p = compare(matrix([dict(video_id="locked_"+s) for s in demo],WORK))
    out["demo"] = dict(zip(demo,p.T.tolist()))
    out["generated"] = compare(matrix([dict(video_id="gen")],root))[:,0].tolist()
    Path("sandbox/nfi_results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


def export():
    heads = fit(valid[valid])
    folder = root.parent/"combined"
    folder.mkdir(exist_ok=True)
    for name,(scale,model) in zip(("xclip","moon"),heads):
        params = dict(mean=scale.mean_,scale=scale.scale_)
        if name=="xclip":
            params.update(W=model.coef_.T,b=model.intercept_)
        else:
            params.update(W=model.coefs_[0],b=model.intercepts_[0],
                          W2=model.coefs_[1],b2=model.intercepts_[1])
        np.savez(folder/(name+".npz"),**params)
    def parts(features):
        return np.array([scores(np.load(folder/(name+".npz")),x)
                         for name,x in zip(("xclip","moon"),features)])
    ref = json.loads(Path("sandbox/nfi_results.json").read_text())
    for key,data,cache in [("combined",val,WORK),("sample",sample,df)]:
        a,b = parts(matrix(data,cache))
        p = (a+b)/2
        y = labels(data)
        masks = {key:np.ones(len(y),bool)}
        if key=="combined":
            c = np.array([r["video_id"].startswith("cdf_") for r in data])
            masks.update(celeb=c,ff_rtfs=~c)
        for k,m in masks.items():
            auc = roc_auc_score(y[m],p[m])
            assert abs(auc-ref[k][1])<1e-8
            keep = m & ((p<.2)|(p>.5)) & (abs(a-b)<=.55)
            fp = sum(keep & (p>.5) & (y==0))
            fn = sum(keep & (p<.2) & (y==1))
            print(k,auc,sum(m),sum(keep),fp,fn)
    (folder/"recipe.json").write_text(json.dumps(dict(xclip_weight=.5,threshold=.35,band=.15,delta=.55)))


if __name__=="__main__":
    import sys
    with threadpool_limits(limits=1):
        export() if "--export" in sys.argv else run()
