"""Collect missing validation pulse records and later prepare the locked test cohort."""
import tempfile
import json
from pathlib import Path
import cv2
import numpy as np
from public_data import PPG, OUT, records, fetch
from tools.camera_common import ensure_analyzable
from ppg.extract import extract_ppg
from public_refit import ROOT


def pulse(path,tmp):
    try:
        d = extract_ppg(ensure_analyzable(str(path),tmp))
        return float(d['coherence']) if d['n_segments'] and np.isfinite(d['coherence']) else None
    except ValueError as exc:
        print(str(exc))
        return None


if __name__=='__main__':
    cv2.setNumThreads(1)
    for fold,src,key,y,name,_ in records():
        if fold!='val' or (PPG/(key+'.npz')).exists() or (OUT/(key+'.json')).exists():
            continue
        target = ROOT/(key+'.json')
        if target.exists():
            continue
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)/'video.mp4'
            fetch(src,name,path)
            c = pulse(path,tmp)
            print(key,c)
            target.write_text(json.dumps(c))
