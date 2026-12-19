import sys, json, time
import cv2
import numpy as np
from pathlib import Path
from backend.pulse import stream

cv2.setNumThreads(1)
paths = {f"real_{i}":f"D:/datasets/camera_test/real_{i}.mp4" for i in range(2,6)}
paths.update({f"source_fake_{i}":f"D:/replay_sources/source_fake_{i}.mp4" for i in range(1,6)})
paths["generated"] = sys.argv[1]
out = {}
for name,path in paths.items():
    start = time.perf_counter()
    rows = list(stream(path))
    elapsed = time.perf_counter()-start
    def median(key):
        valid = [r[key] for r in rows if r[key] is not None]
        return round(float(np.median(valid)),3) if valid else None
    out[name] = dict(windows=len(rows),accepted=sum(r["bpm"] is not None for r in rows),
                     coherence=median("coherence"),bpm=median("bpm"),
                     first=round(rows[0]["elapsed"],3) if rows else None,
                     duration=round(rows[-1]["seconds"],3) if rows else None,
                     total=round(elapsed,3))
    print(name,out[name])
Path("sandbox/pulse_results.json").write_text(json.dumps(out,indent=2)+"\n")
