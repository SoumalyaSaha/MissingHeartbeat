"""Compare low-level crop cues before and after common preprocessing."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score as auc
from sklearn.ensemble import ExtraTreesClassifier
from celeb import CACHE, combined, donor, rows
from normalized import normalize


def cues(clips):
    features = []
    for image in clips[:, 3]:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        residual = cv2.Laplacian(gray, cv2.CV_32F)
        diff = np.abs(np.diff(gray.astype(float), axis=1))
        features.append([gray.std(), residual.std(), np.mean(np.abs(residual)),
                         np.mean(residual == 0), diff.mean(), np.mean(diff == 0),
                         diff[:, 7::8].mean() - diff.mean(),
                         len(cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])])
    return np.mean(features, axis=0)


def check(r):
    clips = np.load(CACHE / (r["video_id"] + ".npy"))
    assert clips.shape == (3, 8, 224, 224, 3)
    processed = normalize(clips)
    return cues(clips), cues(processed), hashlib.sha256(processed).digest()


def main():
    data = combined()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        before, after, hashes = zip(*pool.map(check, data))
    y = np.array([int(r["label"]) for r in data])
    tr = np.array([r["split"] == "train" for r in data])
    orig = rows()
    shared = set.intersection(*[{donor(r) for r in orig if r["split"] == s and donor(r)}
                                for s in ("train", "val")])
    result = {"overlapping_photo_ids": len(shared), "train_removed": len(orig) -
              sum(not r["video_id"].startswith("cdf_") for r in data),
              "shared_normalized_stacks": len(set(np.array(hashes)[tr]) & set(np.array(hashes)[~tr]))}
    assert not any(donor(r) in shared for r in data if r["split"] == "train")
    for tag in ("ff_", "rtfs_", "cdf_"):
        part = np.array([r["video_id"].startswith(tag) for r in data])
        fit, val = tr & part, ~tr & part
        for key, feat in [("before", before), ("after", after)]:
            x = np.stack(feat)
            classifier = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=4, random_state=42)
            p = classifier.fit(x[fit], y[fit]).predict_proba(x[val])[:, 1]
            result[tag+key] = auc(y[val], p)
    print(result)
    Path("sandbox/artifacts.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
