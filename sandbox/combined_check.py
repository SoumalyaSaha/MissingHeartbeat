"""Exercise real uploads. Pass generated clip and owner clips as arguments."""
import sys
import json
from pathlib import Path
import requests

paths = [Path(f"D:/datasets/camera_test/real_{i}.mp4") for i in range(1,6)]
paths += [Path(f"D:/replay_sources/source_fake_{i}.mp4") for i in range(1,6)]
paths += list(map(Path,sys.argv[1:]))
for p in paths:
    with p.open("rb") as f:
        r = requests.post("http://127.0.0.1:8013/analyze",files={"file":(p.name,f,"video/mp4")},timeout=240)
    r.raise_for_status()
    d = r.json()
    print(p.stem if p!=paths[10] else "generated",json.dumps({k:d.get(k) for k in
          ["label","appearance","verdict_score","coherence","n_windows","pulse_windows","message"]}),flush=True)
