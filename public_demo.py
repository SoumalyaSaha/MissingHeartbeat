"""Python 3.11. Download verified assets and run the public-only demo."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import urllib.request
import venv

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'sandbox/cache'
HEADS = CACHE/'public'
DIGESTS = {
    'xclip.npz':'70b08ff39a4653c273bd3bf111a370733e465573f590954bac5c797f0aba81b2',
    'moon.npz':'c40f27061bede3086b158153264779f60961b9ee874b5e9afe7e40eb27b6cf25'}
LANDMARK = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def get(url,path,sha):
    if path.exists() and digest(path)==sha:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.part')
    try:
        urllib.request.urlretrieve(url,tmp)
        if digest(tmp)!=sha:
            raise ValueError(f'Checksum mismatch for {path.name}')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--heads-url',default='http://127.0.0.1:8791')
    parser.add_argument('--port',type=int,default=8015)
    args = parser.parse_args()
    if sys.version_info[:2]!=(3,11):
        raise SystemExit('Use Python 3.11')
    os.chdir(ROOT)
    tmp = ROOT/'cache/tmp'
    tmp.mkdir(parents=True,exist_ok=True)
    os.environ.update(TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),
                      HF_HOME=str(CACHE/'hf'),HF_HUB_OFFLINE='1',
                      OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                      PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    import tempfile
    tempfile.tempdir=str(tmp)
    for name,sha in DIGESTS.items():
        get(args.heads_url.rstrip('/')+'/'+name,HEADS/name,sha)
    (HEADS/'recipe.json').write_text(json.dumps(dict(xclip_weight=.8,real=.1,fake=.75,delta=.45)))
    v = ROOT/'venv'
    py = v/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not py.exists():
        venv.create(v,with_pip=True)
    req = ROOT/'requirements-public.txt'
    stamp = v/'public.sha'
    if not stamp.exists() or stamp.read_text()!=digest(req):
        pip = [str(py),'-m','pip','--isolated','install','--disable-pip-version-check',
               '--no-cache-dir','--no-compile','--only-binary=:all:']
        subprocess.run(pip+['--index-url','https://download.pytorch.org/whl/cpu','torch==2.8.0'],check=True)
        subprocess.run(pip+['-r',str(req)],check=True)
        stamp.write_text(digest(req))
    runpy.run_path('sandbox/fetch.py')
    get('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        ROOT/'models/face_landmarker.task',LANDMARK)
    subprocess.run([str(py),'-m','uvicorn','backend.main:app','--host','127.0.0.1',
                    '--port',str(args.port)],check=True)


if __name__=='__main__':
    main()
