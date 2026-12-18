"""Cross-source audit, no held-out test data."""
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score as auc
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from crops import CACHE, ROOT, rows

KEYS = ["video", "motion", "mean3", "std3", "mean6", "std6", "mean9", "std9"]


def matrix(data, folder=CACHE):
    x, m = [], []
    for r in data:
        f = r["video_id"] + ".npz"
        with np.load(folder / f) as d:
            x.append(np.concatenate([d[k] for k in KEYS]))
        with np.load(folder / "moon" / f) as d:
            m.append(d["video"])
    return np.stack(x).astype(float), np.stack(m).astype(float)


def models():
    return [make_pipeline(StandardScaler(), estimator) for estimator in (
        LogisticRegression(C=.1, class_weight="balanced", max_iter=3000),
        MLPClassifier(hidden_layer_sizes=(64,), alpha=1, max_iter=300, random_state=42))]


def metadata(r):
    p = ROOT / r["path"]
    cap = cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    assert cap.isOpened(), p
    w, h, fps, frames, codec = [cap.get(i) for i in (3, 4, 5, 7, 6)]
    cap.release()
    with open(CACHE / (r["video_id"] + ".npy"), "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return [w, h, fps, frames, codec, p.stat().st_size*8/(w*h*frames)], digest


def main():
    data = rows()
    y = np.array([int(r["label"]) for r in data])
    tr = np.array([r["split"] == "train" for r in data])
    ff = np.array([r["path"].startswith("ffpp/") for r in data])
    assert all((int(r["label"]) == 0) == (r["path"].split("/")[1] in
               ("original_sequences", "original_videos")) for r in data)
    print("loading")
    features = matrix(data)
    result = {}
    for source, mask in [("FF", ff), ("RTFS", ~ff), ("both", np.ones(len(y), bool))]:
        ps = []
        for x, model in zip(features, models()):
            fit = tr & mask
            model.fit(x[fit], y[fit])
            ps.append(model.predict_proba(x)[:, 1])
        ps.append(.55*ps[0]+.45*ps[1])
        for dest, part in [("FF", ff), ("RTFS", ~ff), ("both", np.ones(len(y), bool))]:
            if dest == "both" and source != "both":
                continue
            v = ~tr & part
            result[source+"->"+dest] = [auc(y[v], p[v]) for p in ps]
            print(source, dest, result[source+"->"+dest])
    with ThreadPoolExecutor(4) as pool:
        meta, digests = zip(*pool.map(metadata, data))
    a = np.array(meta)
    np.save(CACHE / "metadata.npy", a)
    result["shared_stacks"] = len(set(np.array(digests)[tr]) & set(np.array(digests)[~tr]))
    ids = [set(i for r in data if r["split"] == split and r["path"].startswith("ffpp/")
               for i in Path(r["path"]).stem.split("_")) for split in ("train", "val")]
    result["shared_ff_ids"] = len(ids[0] & ids[1])
    result["shared_groups"] = 0  # asserted by rows()
    result["label_mismatches"] = 0
    for name, mask in [("FF", ff), ("RTFS", ~ff), ("both", np.ones(len(y), bool))]:
        for desc, x in [("resolution", a[:, :2]), ("format", a[:, :5]),
                        ("bits_per_pixel_frame", a[:, 5:]), ("all", a),
                        ("source", ff[:, None])]:
            fit, v = tr & mask, ~tr & mask
            head = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=4, random_state=42)
            score = head.fit(x[fit], y[fit]).predict_proba(x[v])[:, 1]
            result[name+" "+desc] = auc(y[v], score)
        for label in (0, 1):
            part = a[mask & (y == label)]
            result[name+" median "+str(label)] = np.median(part, axis=0).tolist()
    print(result)
    Path("sandbox/transfer.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
