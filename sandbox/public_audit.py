"""Anonymous verification against pinned publisher annotations."""
import csv
import io
import requests
from public_data import SOURCES, records

session = requests.Session()
session.trust_env = False
repo,rev = SOURCES['rtfs']


def metadata(name):
    r = session.get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}.csv',timeout=60)
    assert r.status_code == 200
    return {x['filename']:x for x in csv.DictReader(io.StringIO(r.text))}


targets = metadata('videos')
swaps = {g:metadata(g) for g in ('inswapper','uniface')}
used = {}
n = 0
for fold,src,key,y,path,keys in records():
    if src!='rtfs':
        continue
    g,file = path.split('/')
    target = swaps[g][file]['video'] if y else file
    actual = {'source:'+targets[target]['id']}
    if y:
        actual.add('donor:'+swaps[g][file]['photo'].rsplit('.',1)[0])
    assert keys==actual,(keys,actual)
    for k in actual:
        assert used.setdefault(k,fold)==fold
    n+=1
print('verified rows',n,'source IDs',sum(k.startswith('source:') for k in used),'donors',sum(k.startswith('donor:') for k in used))
