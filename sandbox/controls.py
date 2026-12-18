"""Fixed historical recipe. No selection on the new domain in this control."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score as auc
from celeb import base, combined, CACHE
from transfer import models, matrix
from crops import rows


def main():
    import embed
    import moon
    hold = [r for r in combined() if r["video_id"].startswith("cdf_") and r["split"] == "val"]
    embed.main(hold)
    moon.main(hold)
    result = {}
    for tag, data in [("original", rows()), ("photo_disjoint", base())]:
        data = data + hold
        train = np.array([r["split"] == "train" for r in data])
        y = np.array([int(r["label"]) for r in data])
        source = np.array([r["video_id"].split("_")[0] for r in data])[~train]
        pred = [model.fit(x[train], y[train]).predict_proba(x[~train])[:, 1]
                for x, model in zip(matrix(data), models())]
        pred.append(.55*pred[0]+.45*pred[1])
        for key, part in [("Celeb", source == "cdf"), ("legacy", source != "cdf"),
                          ("RTFS", source == "rtfs")]:
            values = [float(auc(y[~train][part], p[part])) for p in pred]
            result[tag+"_"+key] = values
            print(tag, key, values)
    Path("sandbox/controls.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
