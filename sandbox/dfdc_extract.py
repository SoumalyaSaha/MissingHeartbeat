"""Stream DFDC samples and training pairs without persisting pixel caches."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import re
import time
import zipfile

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from dfdc_sample import SAMPLE, OUT, guard
from crops import face_crops
from normalized import normalize
from rescue_fit import scores
from transfer import matrix
import embed
import moon

ARCHIVE = Path("D:/dfdc_train_part_01.zip")
HEADS = Path("models/appearance")


def plan():
    sample = json.loads((SAMPLE / "metadata.json").read_text())
    with zipfile.ZipFile(ARCHIVE) as z:
        prefix = "dfdc_train_part_1/"
        rows = json.loads(z.read(prefix+"metadata.json"))
        assert not set(rows).intersection(sample)
        grouped = defaultdict(list)
        for filename, row in rows.items():
            assert row["split"] == "train"
            if row["label"] == "FAKE":
                grouped[row["original"]].append(filename)
        rng = random.Random(42)
        originals = sorted(k for k in grouped if rows[k]["label"] == "REAL")
        rng.shuffle(originals)
        originals = originals[:400]
        ntest = round(.2*len(originals))
        selected = []
        for i, orig in enumerate(originals):
            fake = rng.choice(sorted(grouped[orig]))
            for label, file in enumerate((orig, fake)):
                selected.append(dict(video_id="part01_"+Path(file).stem, filename=file,
                                     label=label, group=orig, chunk="01",
                                     split="test" if i < ntest else "train"))
    interim = [dict(video_id="sample_"+Path(k).stem, filename=k, split="sample",
                    label=int(v["label"] == "FAKE"), group=v.get("original", k), chunk="sample")
               for k, v in sorted(sample.items())]
    assert len(selected) == len({r["filename"] for r in selected})
    assert not {r["group"] for r in selected}.intersection(r["group"] for r in interim)
    assert not set.intersection(*[{r["group"] for r in selected if r["split"] == s}
                                  for s in ("train", "test")])
    return interim, selected


def wrapper(r):
    return SAMPLE / (r["filename"]+".zip")


def prepare(r):
    guard()
    assert re.fullmatch(r"[a-z]+\.mp4", r["filename"])
    path = OUT / (r["video_id"]+".mp4")
    assert path.resolve().parent == OUT
    sample = r["split"] == "sample"
    with zipfile.ZipFile(wrapper(r) if sample else ARCHIVE) as z:
        name = ("" if sample else "dfdc_train_part_1/")+r["filename"]
        assert z.getinfo(name).file_size < 100_000_000
        video = z.read(name)
    r["sha256"] = hashlib.sha256(video).hexdigest()
    path.write_bytes(video)
    crops = face_crops(path)
    if len(crops):
        crops = normalize(crops)
        r["crop_digest"] = hashlib.sha256(crops).hexdigest()
    return dict(video_id=r["video_id"], crops=crops)


def process(batch, pool):
    guard()
    images = list(pool.map(prepare, batch))
    with contextlib.redirect_stdout(io.StringIO()):
        embed.main(images, OUT)
        moon.main(images, OUT / "moon")
    for r, image in zip(batch, images):
        key = r["video_id"]
        r["clips"] = len(image["crops"])
        for folder in (OUT, OUT / "moon"):
            with np.load(folder / (key+".npz")) as d:
                assert int(d["count"]) == r["clips"]
        (OUT / (key+".json")).write_text(json.dumps(r))
        path = OUT / (key+".mp4")
        assert path.resolve().parent == OUT
        path.unlink()
        if r["split"] == "sample":
            tmp = wrapper(r)
            assert tmp.resolve().parent == SAMPLE and tmp.name.endswith(".mp4.zip")
            tmp.unlink()
    print("free", __import__("shutil").disk_usage(OUT).free)


def current(data):
    p = np.full(len(data), .5)
    mask = np.array([r["clips"] > 0 for r in data])
    x, m = matrix([r for r in data if r["clips"]], OUT)
    recipe = json.loads((HEADS / "recipe.json").read_text())
    w = recipe["xclip_weight"]
    with np.load(HEADS / "xclip.npz") as hx, np.load(HEADS / "moon.npz") as hm:
        p[mask] = w*scores(hx, x) + (1-w)*scores(hm, m)
    return p


def main():
    cv2.setNumThreads(1)
    (OUT / "moon").mkdir(exist_ok=True, parents=True)
    interim, selected = plan()
    print("sample", len(interim), "chunk", len(selected))
    with ThreadPoolExecutor(4) as pool:
        for name, data in (("sample", interim), ("part01", selected)):
            pending = []
            for r in data:
                record = OUT / (r["video_id"]+".json")
                if record.exists():
                    cached = json.loads(record.read_text())
                    assert all(cached[k] == v for k, v in r.items())
                    r.update(cached)
                else:
                    pending.append(r)
            while pending:
                guard()
                available = [r for r in pending if name != "sample" or
                             (wrapper(r).exists() and zipfile.is_zipfile(wrapper(r)))]
                if len(available) < min(8, len(pending)):
                    time.sleep(2)
                    continue
                batch = available[:12]
                process(batch, pool)
                for r in batch:
                    pending.remove(r)
                print(name, len(data)-len(pending), "of", len(data))
            (OUT / (name+".json")).write_text(json.dumps(data))
            if name == "sample":
                p = current(data)
                y = np.array([r["label"] for r in data])
                result = dict(real=int(sum(y == 0)), fake=int(y.sum()),
                              no_face=sum(not r["clips"] for r in data),
                              auc=float(roc_auc_score(y, p)))
                print("interim", result)
                Path("sandbox/dfdc_interim.json").write_text(json.dumps(result, indent=2)+"\n")
    print("complete")


if __name__ == "__main__":
    main()
