"""One comparison on held-out DFDC groups. No tuning against the comparison."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from celeb import WORK, combined
from dfdc_sample import OUT, guard
from rescue_fit import scores
from transfer import matrix, models

HEADS = Path("models/appearance")
RESULT = Path("sandbox/dfdc_results.json")
CANDIDATE = OUT / "candidate"


def get_scores(folder, features, weight):
    with np.load(folder / "xclip.npz") as hx, np.load(folder / "moon.npz") as hm:
        return weight*scores(hx, features[0]) + (1-weight)*scores(hm, features[1])


def train(old, extra):
    y = np.array([int(r["label"]) for r in old + extra])
    legacy, new = matrix(old, WORK), matrix(extra, OUT)
    for name, pipeline, x, add in zip(("xclip", "moon"), models(), legacy, new):
        pipeline.fit(np.vstack([x, add]), y)
        scaler, head = pipeline[0], pipeline[1]
        params = dict(mean=scaler.mean_, scale=scaler.scale_)
        if name == "xclip":
            params.update(W=head.coef_.T, b=head.intercept_)
        else:
            params.update(W=head.coefs_[0], b=head.intercepts_[0],
                          W2=head.coefs_[1], b2=head.intercepts_[1])
        np.testing.assert_allclose(scores(params, x), pipeline.predict_proba(x)[:, 1], atol=1e-9)
        np.savez(CANDIDATE / (name+".npz"), **params)


def compare():
    if RESULT.exists():
        raise SystemExit("Comparison already recorded")
    guard()
    records = json.loads((OUT / "part01.json").read_text())
    sample = json.loads((OUT / "sample.json").read_text())
    train_rows = [r for r in records if r["split"] == "train"]
    held = [r for r in records if r["split"] == "test"]
    for key in ("group", "sha256", "crop_digest"):
        def values(items):
            return {r[key] for r in items if r.get(key)}
        assert values(train_rows).isdisjoint(values(held))
        assert values(records).isdisjoint(values(sample))
    for subset in (train_rows, held):
        for group in {r["group"] for r in subset}:
            assert sorted(r["label"] for r in subset if r["group"] == group) == [0, 1]
    assert (len(train_rows), len(held)) == (172, 44)
    base = combined()
    old = [r for r in base if r["split"] == "train"]
    val = [r for r in base if r["split"] == "val"]
    assert len(old) == 1578 and len(val) == 422
    extra = [r for r in train_rows if r["clips"]]
    y = np.array([int(r["label"]) for r in val])
    celeb = np.array([r["video_id"].startswith("cdf_") for r in val])
    val_x = matrix(val, WORK)
    demo = [dict(video_id=f"locked_{kind}_{i}") for kind in ("source_fake", "real")
            for i in range(1, 6)]
    demo_x = matrix(demo, WORK)
    recipe = json.loads((HEADS / "recipe.json").read_text())
    assert recipe == json.loads(Path("sandbox/rescue.json").read_text())["recipe"]
    CANDIDATE.mkdir(exist_ok=True)
    # Load held-out vectors once, retain them for the two fixed measurements.
    target = np.array([r["label"] for r in held])
    have = np.array([bool(r["clips"]) for r in held])
    test_x = matrix([r for r in held if r["clips"]], OUT)

    def measure(folder, w):
        p = np.full(len(held), .5)
        p[have] = get_scores(folder, test_x, w)
        return float(roc_auc_score(target, p))

    before = measure(HEADS, recipe["xclip_weight"])
    # Do not expose the baseline score until fitting and selection are complete.
    train(old, extra)
    px = get_scores(CANDIDATE, val_x, 1.)
    pm = get_scores(CANDIDATE, val_x, 0.)
    grid = np.linspace(0., 1., 21)
    aucs = [float(roc_auc_score(y, w*px + (1-w)*pm)) for w in grid]
    w = float(grid[np.argmax(aucs)])
    p = w*px + (1-w)*pm
    fpr, tpr, cut = roc_curve(y, p, drop_intermediate=False)
    j = int(np.argmax(tpr-fpr))
    threshold = float((cut[j] + cut[j+1])/2)
    new_recipe = dict(xclip="xclip_lr1", moon="moon_mlp", xclip_weight=w, threshold=threshold)
    (CANDIDATE / "recipe.json").write_text(json.dumps(new_recipe))
    after = measure(CANDIDATE, w)
    ten = get_scores(CANDIDATE, demo_x, w)
    nfake = int(sum(ten[:5] > threshold+.1))
    nreal = int(sum(ten[5:] < threshold-.1))
    ca = float(roc_auc_score(y[celeb], p[celeb]))
    report = dict(chunk="01", train=len(extra), test=len(held), train_groups=len(train_rows)//2,
                  held_groups=len(held)//2, no_face_test=int(sum(~have)), baseline_auc=before,
                  candidate_auc=after, recipe=new_recipe, blend_grid_auc=aucs,
                  celeb_validation=ca, combined_validation=max(aucs),
                  ff_rtfs_validation=float(roc_auc_score(y[~celeb], p[~celeb])),
                  demo_scores=ten.tolist(), binary_fake=int(sum(ten[:5] >= threshold)),
                  binary_real=int(sum(ten[5:] < threshold)), band_fake=nfake, band_real=nreal,
                  abstentions=int(sum((ten >= threshold-.1) & (ten <= threshold+.1))),
                  accept=after > before and ca >= .90 and min(nfake, nreal) >= 4)
    with RESULT.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report)


if __name__ == "__main__":
    compare()
