"""Prepare the Task 3 stress set: 12 held-out videos x 3 transforms.

The originals are already in the frozen embedding cache, so only the
transformed files need encoder inference.  Videos and intermediate
artifacts stay out of git (results/calibration/artifacts/).
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path("D:/heartbeat_calibration")
DATASETS = Path("D:/datasets")
ART = ROOT / "results" / "calibration" / "artifacts" / "stress"
JOBS = ART / "jobs.json"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Local generative candidates.  Only the first has an asserted synthetic
# origin (prompt filename + brief); the two Downloads files are unverified
# and excluded from claims (see results/calibration/PROVENANCE.md).
GENERATIVE = [
    ("gen_prompt_indian_man", Path("D:/generate a video of a indian man 257661 aki.mp4"), 1),
    ("gen_avatar", Path("C:/Users/soumalyasaha/Downloads/avatar-1797360777898359298-2-working-attempt-36762cdfaebb.mp4"), None),
    ("gen_unknown_hash", Path("C:/Users/soumalyasaha/Downloads/18678966aab90072d98e0489df0fd249c24e0866edf63c9149bfbee85ebb9a19.mp4"), None),
]

VARIANTS = {
    "recompress": ["-an", "-c:v", "libx264", "-crf", "35", "-preset", "veryfast",
                   "-pix_fmt", "yuv420p"],
    "downscale": ["-an", "-vf", "scale=trunc(iw/4)*2:trunc(ih/4)*2",
                  "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                  "-pix_fmt", "yuv420p"],
    "crop": ["-an", "-vf", "crop=trunc(iw*0.7/2)*2:trunc(ih*0.7/2)*2",
             "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
             "-pix_fmt", "yuv420p"],
}


def select():
    with open(ROOT / "data" / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    strata = {}
    for r in rows:
        source = "FF++" if r["path"].startswith("ffpp/") else "RTFS"
        strata.setdefault((source, int(r["label"])), []).append(r)
    rng = random.Random(42)
    picked = []
    for key in sorted(strata):
        pool = [r for r in strata[key] if (DATASETS / r["path"]).is_file()]
        if len(pool) < 3:
            raise SystemExit(f"not enough videos for {key}: {len(pool)}")
        picked.extend(rng.sample(pool, 3))
        print(key, "picked", [r["video_id"] for r in picked[-3:]])
    return picked


def transcode(src, dst, args):
    if dst.exists():
        return
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", str(src), *args, str(dst)]
    subprocess.run(cmd, check=True)


def main():
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "videos").mkdir(exist_ok=True)
    selected = select()
    jobs = []
    for r in selected:
        src = DATASETS / r["path"]
        for variant, args in VARIANTS.items():
            dst = ART / "videos" / f"{r['video_id']}_{variant}.mp4"
            transcode(src, dst, args)
            jobs.append({
                "id": f"{r['video_id']}_{variant}",
                "video_id": r["video_id"],
                "variant": variant,
                "label": int(r["label"]),
                "source": "FF++" if r["path"].startswith("ffpp/") else "RTFS",
                "group": "stress",
                "path": str(dst),
                "original": str(src),
            })
            print("wrote", dst.name, flush=True)
    for name, path, label in GENERATIVE:
        if not path.is_file():
            print("missing generative clip", path)
            continue
        jobs.append({
            "id": name, "video_id": name, "variant": "generative",
            "label": label, "source": "local-generative", "group": "generative",
            "path": str(path), "original": str(path),
        })
    JOBS.write_text(json.dumps(jobs, indent=2) + "\n")
    print(f"\n{len(jobs)} jobs -> {JOBS}")


if __name__ == "__main__":
    main()
