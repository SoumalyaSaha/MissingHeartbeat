"""Public-only feature preparation from pinned public files and normalized caches."""
import csv
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from crops import CACHE, face_crops
from normalized import normalize

OUT = CACHE / 'public_v1'
NFI = CACHE / 'nfi'
RT = CACHE / 'rescue'
PPG = Path('cache/ppg/chrom256-v2')
SOURCES = {
    'rtfs': ('kontur-ai/rtfs-10k', '83063ae33220e8da968587d4365bd986c7005835'),
    'nfi': ('NetherlandsForensicInstitute/synthetic-portrait-videos',
            '53f07ed31127fa21c2bd7db4e043dd1770f9a921')}
FOLDS = ('train', 'val', 'test')


def records():
    with open('data/manifest.csv', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['path'].startswith('rtfs/')]
    assert len(rows) == 800
    # Preserve test first, then validation. Remove donor collisions upstream.
    used = set()
    for fold in reversed(FOLDS):
        seen = set()
        for r in rows:
            if r['split'] != fold:
                continue
            y = int(r['label'])
            keys = {'source:'+r['group_id']}
            if y:
                keys.add('donor:'+r['path'].rsplit('_',2)[1])
            if keys & used:
                continue
            seen.update(keys)
            yield fold, 'rtfs', r['video_id'], y, r['path'][5:], keys
        used.update(seen)
    files = json.loads((NFI/'index.json').read_text())
    assert len(files)==127
    for i,name in enumerate(files):
        gen = name.split('/')[1]
        fold = {'Runway_SYN':'test','Pika_SYN':'val'}.get(gen,'train')
        yield fold, 'nfi', str(i), 1, name, {'generator:'+gen}


def pair(folder,key):
    return [folder/(key+'.npz'),folder/'moon'/(key+'.npz')]


def fetch(src, name, dest):
    import requests
    repo, revision = SOURCES[src]
    with requests.Session() as session:
        session.trust_env = False
        url = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}'
        for attempt in range(4):
            try:
                with session.get(url, stream=True, timeout=45) as r:
                    if r.status_code != 200:
                        raise requests.RequestException(str(r.status_code))
                    with dest.open('wb') as f:
                        for block in r.iter_content(1024*1024):
                            if shutil.disk_usage(OUT).free < 5*2**30 + 50000000:
                                raise RuntimeError('disk reserve')
                            f.write(block)
                return
            except requests.RequestException:
                if attempt==3:
                    raise RuntimeError(name) from None


def prepare():
    import torch
    from tools.camera_common import ensure_analyzable
    from ppg.extract import extract_ppg
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    (OUT/'moon').mkdir(parents=True,exist_ok=True)
    jobs = list(records())
    for suffix in ['070208','070501','071336','071420']:
        name = 'VID20261219'+suffix
        jobs.append(('owner','owner',name,None,'D:/datasets/camera_test/'+name+'.mp4',set()))
    for i,(fold,src,key,y,name,_) in enumerate(jobs):
        folder = {'owner':OUT,'rtfs':RT,'nfi':NFI}[src]
        need = not all(p.exists() for p in pair(folder,key))
        if need:
            folder = OUT
            need = not all(p.exists() for p in pair(folder,key))
        pulse = OUT/(key+'.json')
        measure = (fold in ('test','owner') or src=='nfi') and not (PPG/(key+'.npz')).exists() and not pulse.exists()
        if not need and not measure:
            continue
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            path = Path(tmp)/'video.mp4'
            if src=='owner':
                path = Path(name)
            else:
                fetch(src,name,path)
            print(i,src,key,flush=True)
            if need:
                import embed, moon
                x = face_crops(path)
                data = [dict(video_id=key,crops=normalize(x) if len(x) else x)]
                embed.main(data,OUT)
                moon.main(data,OUT/'moon')
            if measure:
                try:
                    d = extract_ppg(ensure_analyzable(str(path),tmp))
                    c = float(d['coherence']) if d['n_segments'] and np.isfinite(d['coherence']) else None
                except ValueError as e:
                    print(str(e))
                    c = None
                pulse.write_text(json.dumps(c))
                print('temp bytes',sum(p.stat().st_size for p in Path(tmp).rglob('*') if p.is_file()))


if __name__=='__main__':
    prepare()
