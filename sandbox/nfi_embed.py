"""Run after nfi_fetch starts. Pass the separate GenAI clip as argv[1]."""
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
import embed, moon
from crops import face_crops
from normalized import normalize
from transfer import matrix
from rescue_fit import scores

cv2.setNumThreads(1)
root = Path("sandbox/cache/nfi")
(root/"moon").mkdir(exist_ok=True)
files = json.loads((root/"index.json").read_text())
assert len(files) == 127
for i in [*range(len(files)), "gen"]:
    p = root/f"{i}.mp4" if i != "gen" else Path(sys.argv[1])
    dest = root/f"{i}.npz"
    if dest.exists() and (root/"moon"/dest.name).exists():
        continue
    for _ in range(300):
        if p.exists():
            break
        time.sleep(2)
    assert p.exists()
    x = face_crops(p)
    row = [dict(video_id=str(i), crops=normalize(x) if len(x) else x)]
    embed.main(row, root)
    moon.main(row, root/"moon")
    if i != "gen":
        p.unlink()
    print("processed", i, len(x))
valid = []
for i in range(127):
    with np.load(root/f"{i}.npz") as f:
        if f["count"]:
            valid.append(i)
a = matrix([dict(video_id=str(i)) for i in valid], root)
p = np.full(127, .5)
p[valid] = sum(scores(np.load(f"models/appearance/{name}.npz"), x)
               for name,x in zip(["xclip","moon"],a))/2
np.save(root/"baseline.npy", p)
for g in sorted({s.split('/')[1] for s in files}):
    z = p[[s.split('/')[1]==g for s in files]]
    print(g, len(z), sum(z>.5996346005367787), sum(z<.3996346005367787))
print("valid", len(valid))
