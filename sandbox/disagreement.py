"""Choose minimum confident errors, breaking ties by greater coverage."""
import json
from pathlib import Path
import numpy as np
from celeb import WORK, combined
from transfer import matrix
from rescue_fit import scores

root = Path("models/appearance")
t = json.loads((root/"recipe.json").read_text())["threshold"]


def parts(x):
    return np.array([scores(np.load(root/f"{k}.npz"),a) for k,a in zip(("xclip","moon"),x)])


def decide(x, delta):
    p = x.mean(0)
    return np.where(abs(x[0]-x[1])>=delta,-1,np.where(p>t+.1,1,np.where(p<t-.1,0,-1)))


val = [r for r in combined() if r["split"]=="val"]
v = parts(matrix(val,WORK))
y = np.array([int(r["label"]) for r in val])
table = {}
for delta in (.15,.2,.25,.3,.35,1.01):
    z = decide(v,delta)
    table[delta] = [int(sum(z>=0)),int(sum((z>=0)&(z!=y))),int(sum(z<0))]
best = min(list(table)[:-1],key=lambda d: (table[d][1],table[d][2]))
names = [f"{k}_{i}" for k in ("real","source_fake") for i in range(1,6)]
x = parts(matrix([dict(video_id="locked_"+s) for s in names],WORK))
gen = parts(matrix([dict(video_id="gen")],Path("sandbox/cache/nfi")))
data = json.loads(Path("sandbox/dfdc_uploads.json").read_text())
out = dict(sweep=table, selected=best, clips={})
for i,name in enumerate(names+["generated"]):
    pair = np.column_stack([x,gen])[:,i:i+1]
    # Submitted upload observations. Generated clip had zero pulse windows.
    pulse = name in data and data[name]["n_windows"]>0 and data[name]["coherence"] is not None
    pred = int(decide(pair,best)[0]) if pulse else -1
    out["clips"][name] = [*pair[:,0],pulse,["REAL","FAKE","LOW"][pred]]
print(out)
Path("sandbox/disagreement.json").write_text(json.dumps(out,indent=2)+"\n")
