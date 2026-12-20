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

from pathlib import Path
import json, hashlib
from public_refit import ROOT

previous = json.loads((ROOT/'pairs.json').read_text())
assert previous==[list(x) for x in selected[:120]]
seen = set()
for filename in ('manifest.csv','manifest_rtfs.csv','manifest_smoke.csv'):
    with open('data/'+filename,newline='') as f:
        for row in csv.DictReader(f):
            path = row['path'].replace(chr(92),'/').removeprefix('rtfs/')
            gen,file = path.split('/',1)
            if gen not in (*swaps,'original_videos'):
                continue
            target = swaps[gen][file]['video'] if gen in swaps else file
            seen.update([('source',targets[target]['id']),('file',file),('file',target)])
            if gen in swaps:
                seen.add(('photo',swaps[gen][file]['photo']))


def keys(item):
    src,target,path,photo = item
    gen,file = path.split('/')
    assert targets[target]['id']==src
    assert swaps[gen][file]['video']==target and swaps[gen][file]['photo']==photo
    return {('source',src),('photo',photo),('file',file),('file',target)}


for item in previous:
    seen.update(keys(item))
available = [r for r in selected[120:] if keys(r).isdisjoint(seen)]
splits = {}
for fold,count in [('train',400),('val',150),('final',200),('spare',None)]:
    sample = available[:count]
    available = available[len(sample):]
    assert count is None or len(sample)==count
    for item in sample:
        k = keys(item)
        assert k.isdisjoint(seen)
        seen.update(k)
    print(fold,len(sample),sum(r[2].startswith('inswapper/') for r in sample))
    splits[fold]=sample
dest = ROOT.parent/'public_v3'
dest.mkdir(exist_ok=True)
raw = json.dumps(splits).encode()
print(hashlib.sha256(raw).hexdigest())
with (dest/'split.json').open('xb') as f:
    f.write(raw)
final, spare = splits['final'],splits['spare']
i = max(i for i,r in enumerate(final) if r[2].startswith('uniface/'))
j = next(j for j,r in enumerate(spare) if r[2].startswith('inswapper/'))
final[i],spare[j] = spare[j],final[i]
for fold,sample in splits.items():
    n = sum(r[2].startswith('inswapper/') for r in sample)
    print(fold,n,len(sample)-n)
    assert fold=='spare' or 2*n==len(sample)

with (dest/'stratified.json').open('xb') as f:
    f.write(json.dumps(splits).encode())
