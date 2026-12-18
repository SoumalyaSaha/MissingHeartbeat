"""Fit train-only frozen-feature heads. Select the blend and cutoff on combined val."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score as auc, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from celeb import WORK, combined
from transfer import KEYS


def load(data, branch):
    folder = WORK if branch == "xclip" else WORK / "moon"
    keys = KEYS if branch == "xclip" else ["video"]
    features = []
    for r in data:
        with np.load(folder / (r["video_id"] + ".npz")) as d:
            features.append(np.concatenate([d[k] for k in keys]))
    return np.array(features, dtype=float)


def scores(params, x):
    z = (x - params["mean"]) / params["scale"]
    z = z @ params["W"] + params["b"]
    if "W2" in params:
        z = np.maximum(z, 0) @ params["W2"] + params["b2"]
    return expit(z.ravel())


def fit(data, branch, y, train):
    x = load(data, branch)
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)
    estimators = {
        "lr001": LogisticRegression(C=.001, class_weight="balanced", max_iter=3000),
        "lr1": LogisticRegression(C=.1, class_weight="balanced", max_iter=3000),
        "mlp": MLPClassifier(hidden_layer_sizes=(64,), alpha=1, max_iter=300, random_state=42)}
    for name, model in estimators.items():
        model.fit(z[train], y[train])
        p = model.predict_proba(z[~train])[:, 1]
        params = dict(mean=scaler.mean_, scale=scaler.scale_)
        if name == "mlp":
            params.update(W=model.coefs_[0], b=model.intercepts_[0],
                          W2=model.coefs_[1], b2=model.intercepts_[1])
        else:
            params.update(W=model.coef_.T, b=model.intercept_)
        np.testing.assert_allclose(p, scores(params, x[~train]), atol=1e-9)
        np.savez(WORK / (branch+"_"+name+".npz"), **params)
        yield branch+"_"+name, p


def main():
    data = combined()
    y = np.array([int(r["label"]) for r in data])
    train = np.array([r["split"] == "train" for r in data])
    target = y[~train]
    source = np.array([r["video_id"].split("_")[0] for r in data])[~train]
    parts = {"FF": source == "ff", "RTFS": source == "rtfs", "legacy": source != "cdf",
             "Celeb": source == "cdf", "combined": np.ones(len(source), bool)}
    assert sum(parts["legacy"]) == 244 and len(source) == 422

    def metrics(p):
        return {k: float(auc(target[m], p[m])) for k, m in parts.items()}

    report = {"train": int(train.sum()), "val": len(target), "heads": {}}
    pred = {}
    for branch in ("xclip", "moon"):
        if len(sys.argv) > 1 and branch != sys.argv[1]:
            continue
        for key, p in fit(data, branch, y, train):
            pred[key] = p
            report["heads"][key] = metrics(p)
            print(key, metrics(p))
    if len(sys.argv) > 1:
        return

    best = -1
    report["pair_best"] = {}
    for a in [k for k in pred if k.startswith("xclip")]:
        for b in [k for k in pred if k.startswith("moon")]:
            candidates = []
            for w in np.linspace(0, 1, 21):
                p = w*pred[a]+(1-w)*pred[b]
                candidates.append((float(auc(target, p)), float(w)))
            value, weight = max(candidates, key=lambda item: item[0])
            report["pair_best"][a+"+"+b] = [value, weight]
            if value > best:
                best = value
                recipe = dict(xclip=a, moon=b, xclip_weight=weight)
                selected = weight*pred[a]+(1-weight)*pred[b]
    # Equal error costs. Use the midpoint of the best decision interval.
    fpr, tpr, thresholds = roc_curve(target, selected, drop_intermediate=False)
    idx = np.argmax(tpr - fpr)
    cutoff = float((thresholds[idx]+thresholds[idx+1])/2)
    recipe["threshold"] = cutoff
    report["recipe"] = recipe
    report["auc"] = metrics(selected)
    for key, mask in parts.items():
        real = mask & (target == 0)
        fake = mask & (target == 1)
        report[key] = dict(real=int(real.sum()), fake=int(fake.sum()),
                           tn=int((selected[real] < cutoff).sum()),
                           tp=int((selected[fake] >= cutoff).sum()))
    print(recipe, report["auc"])
    Path("sandbox/rescue.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
