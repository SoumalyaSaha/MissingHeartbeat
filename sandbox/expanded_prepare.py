"""Bounded anonymous download queue and single GPU worker. Run dev or final."""
import hashlib
import json
import sys
import tempfile
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
import embed, moon
from public_prepare import pulse
from public_data import fetch, face_crops, normalize, pair, OUT

ROOT = OUT.parent/'public_v3'


def splits():
    raw = (ROOT/'stratified.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='6cb694cbfba3d0660f1fbfb97ae7048a874023807e5f6c1db4737cbc89c2925d'
    return json.loads(raw)


def jobs(fold):
    for i,(_,video,fake,_) in enumerate(splits()[fold]):
        for label,name in enumerate(['original_videos/'+video,fake]):
            yield f'{fold}_{i}_{label}',name


def download(name):
    tmp = tempfile.TemporaryDirectory(dir=ROOT)
    path = Path(tmp.name)/'clip.mp4'
    try:
        fetch('rtfs',name,path)
    except Exception:
        tmp.cleanup()
        raise
    return tmp,path


def main(mode):
    assert mode in ('dev','final')
    if mode=='final':
        assert (ROOT/'nfi_pass.json').exists()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    (ROOT/'moon').mkdir(exist_ok=True)
    todo = [(key,n) for fold in (['final'] if mode=='final' else ['train','val'])
            for key,n in jobs(fold) if not all(p.exists() for p in
            pair(ROOT,key)+[ROOT/(key+'.json')])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {i:pool.submit(download,n) for i,(_,n) in enumerate(todo[:4])}
        for i,(key,name) in enumerate(todo):
            tmp,path = tasks.pop(i).result()
            with tmp:
                if i+4<len(todo):
                    tasks[i+4] = pool.submit(download,todo[i+4][1])
                crops = face_crops(path)
                data = [dict(video_id=key,crops=normalize(crops) if len(crops) else crops)]
                embed.main(data,ROOT)
                moon.main(data,ROOT/'moon')
                c = None if key.startswith('train') else pulse(path,tmp.name)
                (ROOT/(key+'.json')).write_text(json.dumps(c))
                print('prepared',key,len(crops),shutil.disk_usage(ROOT).free,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
