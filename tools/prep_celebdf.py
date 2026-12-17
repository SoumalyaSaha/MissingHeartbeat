"""Prepare a Celeb-DF v2 cross-dataset subset from the local zip.

Uses the official List_of_testing_videos.txt, takes a balanced subset
(real: Celeb-real + YouTube-real, fake: Celeb-synthesis), extracts only
those files and writes data/manifest_celebdf.csv (all rows split=test,
group_id = connected identity component).

Usage: python tools/prep_celebdf.py --zip D:\\Celeb-DF-v2.zip \
    --out-dir D:\\datasets\\celeb_df --n-real 60 --n-fake 60
"""

import argparse
import csv
import os
import random
import zipfile

FIELDS = ["video_id", "path", "label", "manipulation", "group_id", "split",
          "fps", "n_frames"]


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def ids_from_name(name):
    base = os.path.splitext(os.path.basename(name))[0]
    ids = base.split("_")[:-1]  # drop the clip number
    return ids or [base]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="D:\\Celeb-DF-v2.zip")
    ap.add_argument("--out-dir", default="D:\\datasets\\celeb_df")
    ap.add_argument("--manifest", default="D:\\heartbeat\\data\\manifest_celebdf.csv")
    ap.add_argument("--n-real", type=int, default=60)
    ap.add_argument("--n-fake", type=int, default=60)
    args = ap.parse_args()

    z = zipfile.ZipFile(args.zip)
    lines = z.read("List_of_testing_videos.txt").decode().strip().split("\n")
    entries = []
    for line in lines:
        lab, name = line.split()
        entries.append((int(lab), name))

    rng = random.Random(42)
    reals = sorted([e for e in entries if e[0] == 0], key=lambda e: e[1])
    fakes = sorted([e for e in entries if e[0] == 1], key=lambda e: e[1])
    rng.shuffle(reals)
    rng.shuffle(fakes)

    # one clip per identity for the real side
    def pick(entries, n, identity_fn):
        seen = set()
        out = []
        for lab, name in entries:
            key = identity_fn(name)
            if key in seen:
                continue
            seen.add(key)
            out.append((lab, name))
            if len(out) >= n:
                break
        return out

    sel_real = pick(reals, args.n_real, lambda n: ids_from_name(n)[0])
    sel_fake = pick(fakes, args.n_fake, lambda n: tuple(ids_from_name(n)))
    sel = sel_real + sel_fake

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    dsu = DSU()
    for lab, name in sel:
        ids = ids_from_name(name)
        for i in ids:
            dsu.find(i)
        for i in ids[1:]:
            dsu.union(ids[0], i)
        dest = os.path.join(args.out_dir, name.replace("/", os.sep))
        if not os.path.exists(dest):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(name) as src, open(dest, "wb") as dst:
                dst.write(src.read())
        rows.append({
            "video_id": "celeb_" + os.path.splitext(os.path.basename(name))[0],
            "path": "celeb_df/" + name,
            "label": lab,
            "manipulation": "original" if lab == 0 else "celebdf-synthesis",
            "group_id": "celeb:" + dsu.find(ids[0]),
            "split": "test", "fps": "", "n_frames": "",
        })
    os.makedirs(os.path.dirname(args.manifest) or ".", exist_ok=True)
    with open(args.manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.manifest, len(rows))
    import collections
    print(collections.Counter((r["label"], r["manipulation"]) for r in rows))


if __name__ == "__main__":
    main()
