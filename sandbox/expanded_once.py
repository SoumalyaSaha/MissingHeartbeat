"""One-shot report from locked settings. Only the fresh RTFS directory is read."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from public_gate import read
from expanded_fit import ROOT
from public_sweep import classify, confusion
from rescue_fit import scores


def run():
    recipe = json.loads((ROOT/'locked.json').read_text())
    logo = json.loads((ROOT/'nfi_pass.json').read_text())
    assert len(logo)==6 and sum(map(sum,logo.values()))==127
    assert sum(v[0] for v in logo.values())/127<=.102
    with np.load(ROOT/'validation.npz') as val:
        assert np.mean(classify(val['x'],val['m'],val['ok'],recipe)[1]!=2)>=.75
    pairs = json.loads((ROOT/'stratified.json').read_text())['final']
    assert len(pairs)==200
    rows = []
    fresh = ROOT
    for i,(_,_,fake,_) in enumerate(pairs):
        for label in range(2):
            key = f'final_{i}_{label}'
            c = json.loads((fresh/(key+'.json')).read_text())
            count,features = read(key,fresh)
            rows.append((label,features,c is not None and np.isfinite(c),fake.split('/')[0]))
    ids = [i for i,r in enumerate(rows) if r[1] is not None]
    a = np.full((2,len(rows)),.5)
    y = np.array([r[0] for r in rows])
    ok = np.array([r[2] for r in rows])
    group = np.array([r[3] for r in rows])
    with (ROOT/'test.started').open('x') as marker:
        marker.write(json.dumps(recipe))
    for i,k in enumerate(('xclip','moon')):
        features = np.vstack([rows[j][1][i] for j in ids])
        with np.load(ROOT/(k+'.npz')) as params:
            a[i,ids] = scores(params,features)
    x,m = a
    p,z = classify(x,m,ok,recipe)
    np.savez(ROOT/'test_scores.npz',x=x,m=m,y=y,p=p,z=z,ok=ok,group=group)
    print('faces',len(ids),'pulse missing',sum(~ok))
    for name in ['all','inswapper','uniface']:
        mask = np.ones(len(y),bool) if name=='all' else group==name
        cm = np.array(confusion(y[mask],z[mask]))
        n = cm.sum()
        covered = cm[:,:2].sum()
        correct = cm.diagonal().sum()
        print(name,cm.tolist(),correct,covered,n,correct/covered,correct/n,covered/n,
              'AUC',roc_auc_score(y[mask],p[mask]),
              'balanced decided',np.mean(cm.diagonal()/cm[:,:2].sum(1)),
              'balanced overall',np.mean(cm.diagonal()/cm.sum(1)))
        if name=='all':
            print('pass',bool(correct/covered>=.8758 and covered/n>=.7251))
    gap = abs(x-m)>recipe['delta']
    band = (p>=recipe['real'])&(p<=recipe['fake'])
    print('gap,band,missing only',gap.sum(),band.sum(),sum(~ok&~gap&~band))


if __name__=='__main__':
    run()
