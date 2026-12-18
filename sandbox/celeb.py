"""Build local-only paired train/validation data from non-test archive members."""
import json
import random
import zipfile
import zlib
from pathlib import Path
import cv2
import numpy as np
from crops import CACHE, rows, extract
from concurrent.futures import ThreadPoolExecutor

WORK = CACHE / "rescue"
ARCHIVE = Path("D:/Celeb-DF-v2.zip")


def donor(r):
    if r["path"].startswith("rtfs/") and r["label"] == "1":
        return r["path"].rsplit("_", 2)[1]


def base():
    data = rows()
    photos = {donor(r) for r in data if r["split"] == "val" and donor(r)}
    return [r for r in data if r["split"] == "val" or donor(r) not in photos]


def pairs(z):
    # Only consult the official exclusion list and ZIP directory for test entries.
    skip = {l.split()[1] for l in z.read("List_of_testing_videos.txt").decode().splitlines() if l.strip()}
    banned = set()
    for i in range(1, 6):
        p = Path(f"D:/replay_sources/source_fake_{i}.mp4")
        crc = zlib.crc32(p.read_bytes())
        match = [f.filename for f in z.infolist() if f.CRC == crc and f.file_size == p.stat().st_size]
        assert len(match) == 1 and match[0].startswith("Celeb-synthesis/")
        banned.update(Path(match[0]).stem.split("_")[:2])
        skip.add(match[0])
    reals, fakes = {}, []
    for n in sorted(set(z.namelist()) - skip):
        if not n.endswith(".mp4") or not n.startswith(("Celeb-real/", "Celeb-synthesis/")):
            continue
        *people, clip = Path(n).stem.split("_")
        if banned.intersection(people):
            continue
        if len(people) == 1:
            reals[(people[0], clip)] = n
        else:
            fakes.append((*people, clip, n))
    rng = random.Random(42)
    people = sorted({k[0] for k in reals})
    rng.shuffle(people)
    rng.shuffle(fakes)
    print("excluded identities", len(banned), "eligible", len(people))
    for split, ids in [("val", set(people[:15])), ("train", set(people[15:]))]:
        choices = {}
        for a, b, clip, n in fakes:
            if {a, b} <= ids and (a, clip) in reals:
                choices.setdefault(reals[a, clip], n)
        print(split, len(ids), len(choices))
        for real, fake in choices.items():
            yield split, real, fake


def prepare():
    WORK.mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        jobs = list(pairs(z))
        data = []
        for split, real, fake in jobs:
            for label, n in enumerate((real, fake)):
                key = "cdf_" + Path(n).stem
                path = (WORK / (key+".mp4")).resolve()
                if not path.exists():
                    path.write_bytes(z.read(n))
                data.append(dict(video_id=key, split=split, label=str(label), path=str(path)))
    assert len(data) == len(set(r["video_id"] for r in data))
    people = [set(p for r in data if r["split"] == s for p in Path(r["path"]).stem.split("_")[1:-1])
              for s in ("train", "val")]
    assert people[0].isdisjoint(people[1])
    print("represented identities", list(map(len, people)))
    (WORK / "rows.json").write_text(json.dumps(data))
    return data


def combined():
    return base() + json.loads((WORK / "rows.json").read_text())


if __name__ == "__main__":
    cv2.setNumThreads(1)
    data = prepare()
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(extract, data), 1):
            if i % 50 == 0:
                print(i)
    print("complete")
