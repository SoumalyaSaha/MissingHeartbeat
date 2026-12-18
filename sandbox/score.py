"""Validation-only comparison. Run from the repository root."""
import json
import sys
import subprocess
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from crops import CACHE, rows

# Keep the reference head identical across runs in a shared checkout.
baseline = CACHE / "baseline"
baseline.mkdir(exist_ok=True)
revision = "fca9d6192e9ebbecd9c0f28a7367505a507711bf"
for module in ("cnn.py", "features.py"):
    source = subprocess.check_output(["git", "show", f"{revision}:model/{module}"])
    (baseline / module).write_bytes(source)
sys.path.insert(0, str(baseline.resolve()))
from cnn import load_cache
from features import FeatureHead, video_features


def predict(x, y, train, val, model):
    scores = np.full(len(y), 0.5)
    have = np.isfinite(x).all(axis=1)
    fit, use = train & have, val & have
    model.fit(x[fit], y[fit])
    p = model.predict_proba(x[use])
    scores[use] = p[:, 1] if p.ndim == 2 else p
    return scores


def save_head(branch, keys, pipeline, x, reference):
    # Store plain numeric arrays locally. Verify a forward pass before saving.
    from scipy.special import expit
    scaler, head = pipeline.steps[0][1], pipeline.steps[1][1]
    if isinstance(head, LogisticRegression):
        layers = [(head.coef_.T, head.intercept_)]
    else:
        layers = list(zip(head.coefs_, head.intercepts_))
    arrays = dict(keys=keys, mean=scaler.mean_, scale=scaler.scale_)
    z = (x - scaler.mean_) / scaler.scale_
    for i, (weights, bias) in enumerate(layers):
        arrays[f"W{i}"] = weights
        arrays[f"b{i}"] = bias
        z = (np.maximum(z, 0) if i else z) @ weights + bias
    np.testing.assert_allclose(expit(z.ravel()), reference, atol=1e-9)
    np.savez(CACHE / (branch + "_head.npz"), **arrays)


def evaluate(branch):
    directory = CACHE if branch == "xclip" else CACHE / "moon"
    data = rows()
    y = np.array([int(r["label"]) for r in data])
    train = np.array([r["split"] == "train" for r in data])
    val = ~train
    ff = np.array([r["path"].startswith("ffpp/") for r in data])
    pulse, embeddings = [], []
    for r in data:
        name = r["video_id"] + ".npz"
        path = Path("cache/ppg/chrom256-v1") / name
        pulse.append(video_features(load_cache(path)) if path.exists() else None)
        with np.load(directory / name) as d:
            embeddings.append(dict(d))

    def stack(items):
        missing = np.full_like(next(x for x in items if x is not None), np.nan)
        return np.stack([x if x is not None else missing for x in items])

    pulse = stack(pulse)
    has_pulse = np.isfinite(pulse).all(axis=1)
    face = np.array([int(e["count"]) > 0 for e in embeddings])
    paired = val & face & has_pulse
    report = {"coverage": {}, "scores": {}}
    for split, mask in [("train", train), ("val", val)]:
        report["coverage"][split] = {
            k: int((mask & m).sum()) for k, m in
            [("total", mask), ("positive", y == 1), ("face", face),
             ("pulse", has_pulse), ("paired", face & has_pulse)]}

    def record(name, s):
        metrics = {k: float(roc_auc_score(y[m], s[m])) for k, m in
                   [("val", val), ("paired", paired), ("ffpp", val & ff),
                    ("rtfs", val & ~ff)]}
        report["scores"][name] = metrics
        print(name, metrics)
        return metrics["val"]

    base = predict(pulse, y, train, val, FeatureHead())
    record("FeatureHead", base)
    sets = {"video": ["video"], "temporal": ["video", "motion"],
            "texture": ["std3", "std6", "std9"],
            "all": ["video", "motion", "mean3", "std3", "mean6", "std6", "mean9", "std9"]}
    if branch == "moon":
        sets = {"video": ["video"]}
    best = -1
    for rep, keys in sets.items():
        x = stack([np.concatenate([e[k] for k in keys]) if ok else None
                   for e, ok in zip(embeddings, face)]).astype(float)
        models = {f"LR C={c}": LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
                  for c in (0.001, 0.1)}
        models["MLP"] = MLPClassifier(hidden_layer_sizes=(64,), alpha=1,
                                      max_iter=300, random_state=42)
        for head, estimator in models.items():
            pipeline = make_pipeline(StandardScaler(), estimator)
            s = predict(x, y, train, val, pipeline)
            name = rep + " " + head
            auc = record(name, s)
            if auc > best:
                best, selected, encoder = auc, name, s
                winner = keys, pipeline, x[val & face], s[val & face]
    report["selected_encoder"] = selected

    def blend(w):
        return np.where(face & has_pulse, w*encoder + (1-w)*base,
                        np.where(face, encoder, base))

    grid = np.linspace(0, 1, 21)
    values = [float(roc_auc_score(y[val], blend(w)[val])) for w in grid]
    weight = float(grid[np.argmax(values)])
    report["blend_auc_by_step"] = values
    report["encoder_weight"] = weight
    mixed = record("blend", blend(weight))
    report["decision"] = "accept" if max(best, mixed) >= 0.60 else "discard"
    if report["decision"] == "accept":
        save_head(branch, *winner)
    np.savez(CACHE / (branch + "_scores.npz"), y=y[val], encoder=encoder[val],
             ids=np.array([r["video_id"] for r in data])[val])
    Path(f"sandbox/{branch}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["coverage"], selected, weight, report["decision"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:] not in (["xclip"], ["moon"]):
            raise SystemExit("Usage: python sandbox/score.py xclip|moon")
        evaluate(sys.argv[1])
