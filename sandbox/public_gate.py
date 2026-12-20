"""Frozen public-only protocol. Run after public_data.py. No checkpoint output."""
import json
import hashlib
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from transfer import models, matrix
from public_data import NFI, RT, PPG, OUT, FOLDS, pair, records


def read(key, folder):
    if not all(p.exists() for p in pair(folder,key)):
        folder = OUT
    with np.load(pair(folder,key)[0]) as x, np.load(pair(folder,key)[1]) as m:
        count = int(x['count'])
        assert count == int(m['count'])
    return count, matrix([dict(video_id=key)],folder) if count else None


def coherence(key):
    path = PPG/(key+'.npz')
    if not path.exists():
        return json.loads((OUT/(key+'.json')).read_text())
    with np.load(path) as d:
        assert str(d['version'])=='chrom256-v2'
        if d['n_segments'] and np.isfinite(d['coherence']):
            return float(d['coherence'])


def decision(a,b,c):
    p = (a+b)*.5
    if c is None or not np.isfinite(c) or abs(a-b)>.55:
        return 2
    return 0 if p<.20 else 1 if p>.50 else 2


def main():
    rows = list(records())
    assert len({(r[1],r[2]) for r in rows})==len(rows)
    seen = set()
    sets = {}
    for fold in FOLDS:
        subset = [r for r in rows if r[0]==fold]
        ids = set().union(*(r[-1] for r in subset))
        assert not ids & seen
        seen.update(ids)
        sets[fold] = subset
        print(fold,Counter((r[1],r[3]) for r in subset),len(ids))
    digests = {}
    def get(row):
        fold,src,key,y,_,_ = row
        count,x = read(key, RT if src=='rtfs' else NFI)
        if x:
            digest = hashlib.sha256(x[0].tobytes()+x[1].tobytes()).digest()
            assert digests.setdefault(digest,fold)==fold
        return count,x

    features = {r[2]:get(r) for r in rows}
    rt_train = [r for r in sets['train'] if r[1]=='rtfs']
    nfi = [r for r in rows if r[1]=='nfi']
    assert len(features)==len(rows)

    def fit(train):
        heads = models()
        y = np.array([r[3] for r in train])
        groups = [np.where(y==i)[0] for i in (0,1)]
        n = max(map(len,groups))
        rng = np.random.default_rng(42)
        idx = rng.permutation(np.concatenate([np.r_[g,rng.choice(g,n-len(g))] for g in groups]))
        for i,head in enumerate(heads):
            a = np.vstack([features[r[2]][1][i] for r in train])
            head.fit(a[idx],y[idx])
        return heads

    def predict(heads,x):
        return [float(h.predict_proba(z)[0,1]) for h,z in zip(heads,x)] if x else [.5,.5]

    def evaluate(heads,items):
        result = []
        for row in items:
            key = row[2]
            count,x = features[key]
            a,b = predict(heads,x)
            c = coherence(key)
            result.append([row[3],a,b,decision(a,b,c),count,c is None])
        return np.array(result)

    def report(table):
        y,a,b,z,counts,missing = table.T
        p = (a+b)/2
        conf = np.array([[sum((y==label)&(z==pred)) for pred in range(3)] for label in (0,1)])
        correct = sum(y==z)
        covered = sum(z!=2)
        print('confusion',conf.tolist(),'counts',Counter(counts))
        print('correct,covered,total',correct,covered,len(y))
        print('accuracy,overall,coverage',correct/covered,correct/len(y),covered/len(y))
        print('auc',roc_auc_score(y,p),'count_auc',roc_auc_score(y,counts))
        print('balanced decided,overall',np.mean(conf.diagonal()/conf[:,:2].sum(1)),
              np.mean(conf.diagonal()/conf.sum(1)))
        gap = abs(a-b)>.55
        band = (p>=.2)&(p<=.5)
        print('missing,gap,band,missing_only',sum(missing),sum(gap),sum(band),sum((missing>0)&~gap&~band))
        return correct/covered>=.8758 and covered/len(y)>=.7251

    # Main fit excludes both Pika (validation) and Runway (test).
    heads = fit(sets['train'])
    val = sets['val']
    prob = [sum(predict(heads,features[r[2]][1]))/2 for r in val]
    print('validation AUC',roc_auc_score([r[3] for r in val],prob))
    rt = evaluate(heads,[r for r in sets['test'] if r[1]=='rtfs'])
    print('RTFS')
    passed = report(rt)
    all_nfi = []
    for g in sorted(set(r[4].split('/')[1] for r in nfi)):
        held = [r for r in nfi if r[4].split('/')[1]==g]
        others = [r for r in nfi if r[4].split('/')[1]!=g]
        fold = evaluate(fit(rt_train+others),held)
        print(g,'REAL FAKE LOW',np.bincount(fold[:,3].astype(int),minlength=3))
        all_nfi.append(fold)
    gen = np.vstack(all_nfi)
    print('NFI REAL FAKE LOW',np.bincount(gen[:,3].astype(int),minlength=3),
          'missing',sum(gen[:,5]),'raw <.2',sum(gen[:,1:3].mean(1)<.2),
          'raw <.4',sum(gen[:,1:3].mean(1)<.4))
    print('gate',bool(passed and np.mean(gen[:,3]==0)<=.102))
    print('pooled cross-fitted descriptive only')
    report(np.vstack([rt,gen]))

    for suffix in ['070208','070501','071336','071420']:
        key = 'VID20261219'+suffix
        a,b = predict(heads,read(key,OUT)[1])
        c = coherence(key)
        print(key,a,b,(a+b)/2,c,decision(a,b,c))
    old = json_load_uploads()
    for key in ['real_'+str(i) for i in range(1,6)]+['source_fake_'+str(i) for i in range(1,6)]+['generated']:
        a,b = predict(heads,read('gen',NFI)[1] if key=='generated' else read('locked_'+key,RT)[1])
        print(key,(a+b)/2,decision(a,b,old[key]))


def json_load_uploads():
    # Read only the previously measured coherence field, never appearance scores.
    from pathlib import Path
    result = {}
    for line in Path('sandbox/cache/check.log').read_text(encoding='utf-16' if Path('sandbox/cache/check.log').read_bytes().startswith(b'\xff\xfe') else 'utf-8').splitlines():
        name, payload = line.split(' ',1)
        result[name] = json.loads(payload)['coherence']
    return result


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
