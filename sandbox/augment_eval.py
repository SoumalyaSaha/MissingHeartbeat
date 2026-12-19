"""Evaluate the fixed training recipe. Pass the generated clip as argument."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from augment import DEST, OUT, Encoder, train_rows
from celeb import WORK, combined
from crops import face_crops
from rescue_fit import scores
from transfer import matrix, models

HEADS = Path("models/appearance")
recipe = json.loads((HEADS / "recipe.json").read_text())
cut = recipe["threshold"]
assert recipe["xclip_weight"] == .5


def verdict(p):
    return "FAKE" if p > cut+.1 else "REAL" if p < cut-.1 else "ABSTAIN"


def compare(heads, features):
    old, new = [], []
    for name, head, x in zip(("xclip", "moon"), heads, features):
        with np.load(HEADS / (name+".npz")) as params:
            old.append(scores(params, x))
        new.append(head.predict_proba(x)[:, 1])
    return np.array([np.mean(old, axis=0), np.mean(new, axis=0)])


def evaluate(path):
    cv2.setNumThreads(1)
    train = train_rows()
    val = [r for r in combined() if r["split"] == "val"]
    sample = json.loads((OUT / "sample.json").read_text())
    assert {r["video_id"] for r in train}.isdisjoint(r["video_id"] for r in val+sample)
    assert len(val) == 422 and len(sample) == 400
    a, b = matrix(val, WORK)
    n = a.shape[1]
    x = np.empty((len(train), 2, n+b.shape[1]))
    for i, r in enumerate(train):
        with np.load(DEST / (r["video_id"]+".npz")) as row:
            x[i] = row["features"]
    y = np.tile([int(r["label"]) for r in train], 2)
    x = np.concatenate([x[:, 0], x[:, 1]])
    heads = models()
    for head, data in zip(heads, (x[:, :n], x[:, n:])):
        head.fit(data, y)
        print("fit", head[1].n_iter_)
    del x, data
    p = compare(heads, (a, b))
    c = np.array([r["video_id"].startswith("cdf_") for r in val])
    result = {}
    def measure(key, rows, pred):
        targets = [int(r["label"]) for r in rows]
        result[key] = [float(roc_auc_score(targets, q)) for q in pred]
        print(key, result[key])
    for name, mask in [("ff_rtfs", ~c), ("celeb", c)]:
        measure(name, [r for r, ok in zip(val, mask) if ok], p[:, mask])
    measure("combined", val, p)
    measure("sample", sample, compare(heads, matrix(sample, OUT)))
    names = [f"{kind}_{i}" for kind in ("source_fake", "real") for i in range(1, 6)]
    demo = [dict(video_id="locked_"+s) for s in names]
    probs = compare(heads, matrix(demo, WORK))
    result["clips"] = dict(zip(names, probs.T.tolist()))
    totals = []
    for q in probs:
        v = [verdict(z) for z in q]
        ok = v[:5].count("FAKE")+v[5:].count("REAL")
        abstain = v.count("ABSTAIN")
        totals.append([ok, 10-ok-abstain, abstain])
    assert totals[0] == [6, 1, 3]
    result["counts"] = totals
    gen = Encoder()(face_crops(path)).astype(float)[None, :]
    result["generated"] = compare(heads, (gen[:, :n], gen[:, n:]))[:, 0].tolist()
    result["pass"] = (all(result[k][1] >= result[k][0]-.01
                          for k in ("combined", "ff_rtfs", "celeb", "sample"))
                      and totals[1][1] < totals[0][1])
    print(json.dumps(result, indent=2))
    Path("sandbox/augment_results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate(sys.argv[1])
