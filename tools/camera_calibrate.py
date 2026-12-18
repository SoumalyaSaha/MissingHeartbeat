"""Calibrate a camera score on the dev clips and evaluate the held-out pair.

Score = logistic(a * (prob_fake - 0.5) + b * (coherence - c) + d), fitted on
the camera-dev clips only (all except real_5 / fake_5). Threshold 0.5;
LOW CONFIDENCE band [0.4, 0.6] or coherence below --min-coherence.

Reports: dev (in-sample + leave-one-out), held-out pair, full 10-clip
confusion matrix, WhatsApp pair separately. Writes
results/camera_calibration.json and appends to results/loop_log.json.

Usage: python tools/camera_calibrate.py
"""

import argparse
import datetime
import json
import os
import sys

import numpy as np

ROOT = "D:\\heartbeat"
sys.path.insert(0, ROOT)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HELD_OUT = ("real_5.mp4", "fake_5.mp4")
WHATSAPP = ("real_3.mp4", "real_4.mp4")


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def verdict_rule(score, coherence, thr, lo, hi, min_coh):
    if lo <= score <= hi or coherence < min_coh:
        return "LOW"
    return "FAKE" if score >= thr else "REAL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=os.path.join(ROOT, "results", "camera_scores.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "camera_calibration.json"))
    ap.add_argument("--min-coherence", type=float, default=0.08)
    ap.add_argument("--low-lo", type=float, default=0.4)
    ap.add_argument("--low-hi", type=float, default=0.6)
    args = ap.parse_args()

    rows = json.load(open(args.scores))
    dev = [r for r in rows if r["clip"] not in HELD_OUT]
    test = [r for r in rows if r["clip"] in HELD_OUT]
    X = np.asarray([[r["prob_fake"], r["coherence"]] for r in rows])
    y = np.asarray([r["label"] for r in rows])
    clips = [r["clip"] for r in rows]

    dev_mask = np.asarray([c not in HELD_OUT for c in clips])
    # center/scale on dev only
    mu = X[dev_mask].mean(0)
    sd = X[dev_mask].std(0) + 1e-8
    Z = (X - mu) / sd

    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(Z[dev_mask], y[dev_mask])
    coef = [float(c) for c in clf.coef_[0]]
    intercept = float(clf.intercept_[0])

    def score(Zin):
        return 1.0 / (1.0 + np.exp(-(Zin @ np.asarray(coef) + intercept)))

    S = score(Z)
    pred = [verdict_rule(S[i], X[i, 1], 0.5, args.low_lo, args.low_hi,
                          args.min_coherence) for i in range(len(rows))]

    def summarize(mask, name):
        yy = y[mask]
        pp = np.asarray([1 if verdict_rule(S[i], X[i, 1], 0.5, args.low_lo,
                                           args.low_hi, args.min_coherence) == "FAKE"
                          else 0 for i in range(len(rows)) if mask[i]])
        cm = np.zeros((2, 2), dtype=int)
        for t, q in zip(yy, pp):
            cm[t, q] += 1
        return {"name": name, "n": int(mask.sum()),
                "auc": auc(yy, S[mask]),
                "accuracy": float(np.mean(pp == yy)) if len(yy) else None,
                "confusion_matrix": cm.tolist()}

    dev_mask = np.asarray([c not in HELD_OUT for c in clips])
    test_mask = ~dev_mask
    wa_mask = np.asarray([c in WHATSAPP for c in clips])

    # leave-one-out on the dev clips for an honest calibration estimate
    loo = []
    idx = np.where(dev_mask)[0]
    for i in idx:
        tr = [j for j in idx if j != i]
        z = Z[tr]
        c = LogisticRegression(C=1.0, max_iter=2000).fit(z, y[tr])
        s = 1.0 / (1.0 + np.exp(-(Z[i] @ c.coef_[0] + c.intercept_[0])))
        pr = 1 if s >= 0.5 else 0
        loo.append({"clip": clips[i], "label": int(y[i]), "score": float(s),
                    "pred": pr, "correct": bool(pr == y[i])})
    loo_acc = float(np.mean([r["correct"] for r in loo])) if loo else None

    table = []
    for i in range(len(rows)):
        table.append({"clip": clips[i], "label": "FAKE" if y[i] else "REAL",
                      "prob_fake": round(float(X[i, 0]), 3),
                      "coherence": round(float(X[i, 1]), 3),
                      "score": round(float(S[i]), 3),
                      "verdict": pred[i],
                      "set": "camera-test" if test_mask[i] else
                             ("whatsapp" if wa_mask[i] else "camera-dev")})

    report = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "score_definition": "sigmoid(a*z_prob_fake + b*z_coherence + intercept)",
        "scaler": {"mu": [float(v) for v in mu], "sd": [float(v) for v in sd]},
        "coef": coef,
        "intercept": intercept,
        "threshold": 0.5,
        "low_band": [args.low_lo, args.low_hi],
        "min_coherence": args.min_coherence,
        "dev": summarize(dev_mask, "camera-dev (8)"),
        "held_out": summarize(test_mask, "camera-test (real_5/fake_5)"),
        "all": summarize(np.ones(len(rows), dtype=bool), "all 10"),
        "whatsapp": summarize(wa_mask, "whatsapp pair"),
        "loo_dev_accuracy": loo_acc,
        "loo_dev": loo,
        "table": table,
        "note": ("8 dev clips are far too few for a stable calibration; "
                 "the held-out pair and LOO numbers are the honest estimate."),
    }
    json.dump(report, open(args.out, "w"), indent=2)

    print("\nclip          label  p_fake  coh    score  verdict   set")
    for r in table:
        print(f"{r['clip']:13s} {r['label']:5s} {r['prob_fake']:.3f}  {r['coherence']:.3f}  "
              f"{r['score']:.3f}  {r['verdict']:7s}  {r['set']}")
    print("\ndev(in-sample)", report["dev"])
    print("held-out pair", report["held_out"])
    print("all 10", report["all"])
    print("whatsapp pair", report["whatsapp"])
    print("LOO accuracy on 8 dev clips", loo_acc)

    lp = os.path.join(ROOT, "results", "loop_log.json")
    entries = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else []
    entries.append({
        "ts": report["ts"], "stage": "camera_calibration",
        "hypothesis": "blend CNN prob with coherence on 8 camera-dev clips",
        "change": {"coef": coef, "intercept": intercept,
                    "threshold": 0.5, "low_band": [args.low_lo, args.low_hi]},
        "dev_auc": report["dev"]["auc"],
        "held_out_auc": report["held_out"]["auc"],
        "held_out_accuracy": report["held_out"]["accuracy"],
        "all10_auc": report["all"]["auc"],
        "loo_dev_accuracy": loo_acc,
    })
    json.dump(entries, open(lp, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
