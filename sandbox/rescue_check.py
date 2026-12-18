"""One locked evaluation. No threshold changes or head fitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
from celeb import WORK, extract
from normalized import encode
from rescue_fit import load, scores


def main():
    out = Path("sandbox/rescue_check.json")
    if out.exists():
        raise SystemExit("Reserved clips already scored")
    frozen = Path("sandbox/rescue.json").read_bytes()
    fit = json.loads(frozen)
    recipe = fit["recipe"]
    files = [(f"source_fake_{i}", Path("D:/replay_sources")) for i in range(1, 6)]
    files.extend((f"real_{i}", Path("D:/datasets/camera_test")) for i in range(1, 6))
    data = [dict(video_id="locked_"+name, path=str(folder/(name+".mp4"))) for name, folder in files]
    assert all(Path(r["path"]).is_file() for r in data)
    for r in data:
        extract(r)
    encode(data)
    predictions = {}
    for branch in ("xclip", "moon"):
        with np.load(WORK / (recipe[branch]+".npz")) as params:
            predictions[branch] = scores(params, load(data, branch))
    w = recipe["xclip_weight"]
    p = w * predictions["xclip"] + (1-w)*predictions["moon"]
    assert len(p) == 10 and np.isfinite(p).all()
    flags = p >= recipe["threshold"]
    result = dict(recipe=recipe, validation_sha256=hashlib.sha256(frozen).hexdigest(),
                  original_scores=p[:5].tolist(), real_scores=p[5:].tolist(),
                  fakes_flagged=int(flags[:5].sum()), reals_correct=int((~flags[5:]).sum()))
    result["accept"] = bool(fit["auc"]["Celeb"] >= .85 and result["fakes_flagged"] >= 4
                            and result["reals_correct"] == 5)
    with out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)


if __name__ == "__main__":
    main()
