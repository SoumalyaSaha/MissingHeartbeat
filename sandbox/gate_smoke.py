import sys
import tempfile
import cv2
import numpy as np
from backend.main import analyze_video_file
cv2.setNumThreads(1)
with tempfile.NamedTemporaryFile(suffix=".avi") as f:
    for video in (False,True):
        if video:
            w = cv2.VideoWriter(f.name,cv2.VideoWriter_fourcc(*"MJPG"),24,(320,240))
            for _ in range(36):
                w.write(np.zeros((240,320,3),np.uint8))
            w.release()
        result = analyze_video_file(f.name)
        print(result)
        assert result["label"]=="LOW CONFIDENCE"
r = analyze_video_file(sys.argv[1])
print({k:r.get(k) for k in ("label","message","verdict_score","n_windows","pulse_windows","coherence")})
assert r["label"]=="LOW CONFIDENCE" and r["n_windows"] and r["coherence"] is None
