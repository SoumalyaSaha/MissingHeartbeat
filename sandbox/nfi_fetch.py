import json, shutil, requests
from pathlib import Path

base = 'https://huggingface.co/'
repo = 'NetherlandsForensicInstitute/synthetic-portrait-videos'
cache = Path('sandbox/cache/nfi')
cache.mkdir(exist_ok=True)
s = requests.Session()
meta = s.get(base+'api/datasets/'+repo, timeout=30).json()
assert meta['cardData']['license'] == 'cc-by-sa-4.0'
files = [x['rfilename'] for x in meta['siblings'] if x['rfilename'].endswith('.mp4')]
print(meta['sha'], len(files), set(x.split('/')[1] for x in files))
(cache/'index.json').write_text(json.dumps(files))
for i, name in enumerate(files):
    if (cache/f'{i}.npz').exists() or (cache/f'{i}.mp4').exists():
        continue
    for attempt in range(4):
        try:
            r = s.get(base+'datasets/'+repo+'/resolve/'+meta['sha']+'/'+name, timeout=45)
            r.raise_for_status()
            assert b'ftyp' in r.content[:32]
            assert shutil.disk_usage(cache).free > 5*2**30+len(r.content)+100000000
            tmp = cache/f'{i}.part'
            tmp.write_bytes(r.content)
            tmp.rename(cache/f'{i}.mp4')
            print(i, name)
            break
        except requests.RequestException:
            if attempt == 3:
                raise RuntimeError(name) from None
