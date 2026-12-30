"""python extra_gnn.py OUT PART : adds the bipartite GNN to the stored results of extra.py (radio, history),
with the same groups and measurements; PART = i/n shares the files among n processes"""

import sys, glob, json
from common import *

OUT, (i, n) = sys.argv[1], map(int, sys.argv[2].split('/'))
SP = dict(combine=0.5)


def put(S, zv, zt):
    th = tune(zv, S['Xv'])
    s = score(zt, S['Xt'], th)
    return dict(f1=s[0], ap=s[1], wrong=s[2], solved=s[3], th=th)


L = sorted(
    glob.glob(f'{OUT}/radio_*.json') + glob.glob(f'{OUT}/history_*.json'),
    key=lambda f: (f.split('_')[-1], f.split('/')[-1]),
)
for f in L[i::n]:
    D = json.load(open(f))
    t0 = time.time()
    name, sd = D['field'], D['seed']
    if 'GNN' in D['res']:
        continue
    S = setup(name, 0.25, sd, {**RADIO, D['key']: D['val']}) if 'key' in D else setup(name, 0.25, sd)
    yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
    if 'share' in D:
        k = int(D['share'] * len(S['Xr']))
        S['Xr'], S['yr'], S['tr'] = S['Xr'][-k:], S['yr'][-k:], S['tr'][-k:]
        S['pi'] = S['Xr'].mean(0)
    m = train(S, GNN, lr=LR['GNN'], P_=S['P'], **SP)
    D['res']['GNN'] = put(S, predict(m, S['yv']), predict(m, yt))
    out = round(D['res']['GNN']['f1'], 4)
    json.dump(D, open(f, 'w'))
    print(f.split('/')[-1], out, f'{time.time() - t0:.0f}s', flush=True)
