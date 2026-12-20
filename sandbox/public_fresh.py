from public_audit import targets, swaps
import csv, random
from collections import defaultdict
from public_data import OUT

with open('data/manifest.csv',newline='') as f:
    old = [r for r in csv.DictReader(f) if r['path'].startswith('rtfs/')]
sources = {r['group_id'] for r in old}
photos = {r['path'].rsplit('_',2)[1]+'.jpg' for r in old if int(r['label'])}
groups = defaultdict(list)
for gen,files in swaps.items():
    for file,r in files.items():
        src = targets[r['video']]['id']
        if src not in sources and r['photo'] not in photos and r['success'].lower()=='true':
            groups[src].append((gen,file,r['video'],r['photo']))
rng = random.Random(42)
order = sorted(groups)
rng.shuffle(order)
selected = []
for src in order:
    options = sorted(groups[src])
    rng.shuffle(options)
    for gen,file,video,photo in options:
        if photo not in photos and gen==('inswapper','uniface')[len(selected)%2]:
            selected.append((src,video,gen+'/'+file,photo))
            photos.add(photo)
            break
print(len(old),len(sources),len(groups),len(selected))

import json
import tempfile
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
import embed, moon
from public_prepare import pulse
from public_data import fetch, face_crops, normalize, pair
from public_refit import ROOT

assert (ROOT/'locked.json').exists()
cv2.setNumThreads(1)
torch.set_num_threads(1)
folder = ROOT/'fresh'
(folder/'moon').mkdir(parents=True,exist_ok=True)
manifest = ROOT/'pairs.json'
sample = selected[:120]
assert len(sample)==len({r[0] for r in sample})==len({r[3] for r in sample})==120
if manifest.exists():
    assert manifest.read_text()==json.dumps(sample)
else:
    manifest.write_text(json.dumps(sample))


def fetch_pair(job):
    key,name = job
    tmp = tempfile.TemporaryDirectory(dir=ROOT)
    path = Path(tmp.name)/'clip.mp4'
    try:
        fetch('rtfs',name,path)
    except Exception:
        tmp.cleanup()
        raise
    return tmp,path


jobs = [(f'{i}_{label}',name) for i,(_,video,fake,_) in enumerate(sample)
        for label,name in enumerate(['original_videos/'+video,fake])]
todo = [(key,n) for key,n in jobs if not all(p.exists() for p in
        pair(folder,key)+[folder/(key+'.json')])]
with ThreadPoolExecutor(max_workers=1) as pool:
    if todo:
        task = pool.submit(fetch_pair,todo[0])
    for i,(key,name) in enumerate(todo):
        tmp,path = task.result()
        with tmp:
            if i+1<len(todo):
                task = pool.submit(fetch_pair,todo[i+1])
            crops = face_crops(path)
            data = [dict(video_id=key,crops=normalize(crops) if len(crops) else crops)]
            embed.main(data,folder)
            moon.main(data,folder/'moon')
            c = pulse(path,tmp.name)
            (folder/(key+'.json')).write_text(json.dumps(c))
            print('prepared',key,shutil.disk_usage(ROOT).free,flush=True)
