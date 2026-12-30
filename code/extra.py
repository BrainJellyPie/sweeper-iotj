"""python extra.py TASK OUT NETWORKS REPETITIONS, with TASK radio, ablate, lost or history : operating
conditions and removal of single parts with neighborhood groups"""

import sys, os, json
from common import *

TASK, OUT, FL, (a, b) = sys.argv[1], sys.argv[2], sys.argv[3].split(','), map(int, sys.argv[4].split('-'))
os.makedirs(OUT, exist_ok=True)
SP = dict(combine=0.5)


def put(S, y, zv, zt, X=None):
    th = tune(zv, S['Xv'])
    s = score(zt, S['Xt'], th)
    return dict(f1=s[0], ap=s[1], wrong=s[2], solved=s[3], th=th)


def one(S, cls, yt, nm=None, **kw):
    m = train(S, cls, P_=S['P'], **{**SP, **(dict(lr=LR[nm]) if nm else {}), **kw})
    return put(S, yt, predict(m, S['yv']), predict(m, yt)), m


def lin(S, yt, rd):
    z = lg(lmmse(S['A'], np.concatenate([S['yv'], yt]), S['Xr'], rd, 0.3))
    n = len(S['yv'])
    return put(S, yt, z[:n], z[n:])


def save(f, R):
    json.dump(R, open(f, 'w'))


for sd in range(a, b + 1):
    for name in FL:
        if TASK == 'radio':  # one property of the radio at a time, decoders trained for it
            for key, val in [
                ('L', 32),
                ('L', 128),
                ('L', 2048),
                ('err', 0.0),
                ('err', 2.0),
                ('err', 3.0),
                ('snr', 0.0),
            ]:
                f = f'{OUT}/radio_{name}_{key}{val:g}_{sd}.json'
                if os.path.exists(f):
                    continue
                rd = {**RADIO, key: val}
                S = setup(name, 0.25, sd, rd)
                yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
                t0 = time.time()
                R = dict(
                    LMMSE=lin(S, yt, rd),
                    MLP=one(S, MLP, yt, 'MLP')[0],
                    LDAMP=one(S, LDAMP, yt, 'LDAMP')[0],
                    Ours=one(S, Sweeper, yt)[0],
                )
                save(f, dict(field=name, seed=sd, key=key, val=val, res=R))
                print(
                    name,
                    key,
                    val,
                    sd,
                    {k: round(v['f1'], 4) for k, v in R.items()},
                    f'{time.time() - t0:.0f}s',
                    flush=True,
                )
        if TASK == 'ablate':
            S = setup(name, 0.25, sd)
            yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
            V = {
                'equal share': dict(ck=dict(parts='prior')),
                'Gaussian approximation': dict(ck=dict(gauss=True)),
                'constant variance': dict(ck=dict(flat=True)),
                'no learned prior': dict(ck=dict(parts='count', relay=0)),
                'no group network': dict(ck=dict(relay=0)),
                'no pairwise matrix': dict(ck=dict(pair=False)),
                'no fully connected network': dict(ck=dict(dense=False)),
                'unit message weights': dict(ck=dict(edge=0)),
                'no combined events': dict(combine=0.0),
                'one round': dict(ck=dict(rounds=1)),
                'two rounds': dict(ck=dict(rounds=2)),
                'separate network for each round': dict(ck=dict(tie=False)),
            }
            for nm, kw in V.items():
                f = f"{OUT}/ablate_{name}_{nm.replace(' ', '-')}_{sd}.json"
                if os.path.exists(f):
                    continue
                t0 = time.time()
                kw = dict(kw)
                ck = dict(kw.pop('ck', {}))
                flat = ck.pop('flat', False)
                S1 = {**S, 'radio': {**S['radio'], 'flat': True}} if flat else S
                r, _ = one(S1, Sweeper, yt, ck=ck, **kw)
                save(f, dict(field=name, seed=sd, variant=nm, res=r))
                print(name, nm, sd, round(r['f1'], 4), round(r['ap'], 4), f'{time.time() - t0:.0f}s', flush=True)
        if TASK == 'lost':  # receivers out of service; the decoders are trained with randomly removed receivers
            f = f'{OUT}/lost_{name}_{sd}.json'
            if os.path.exists(f):
                continue
            S = setup(name, 0.25, sd)
            t0 = time.time()
            yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
            R = []
            mo = train(S, Sweeper, P_=S['P'], drop=0.6, **SP)
            for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                on = lambda y, s: (
                    (np.random.default_rng(s).random((1, y.shape[1])) >= q).astype('f4').repeat(len(y), 0)
                    if q
                    else np.ones_like(y)
                )
                for rep in range(4 if q else 1):  # four random selections of the receivers
                    ov, ot = on(S['yv'], 40 + rep), on(yt, 40 + rep)
                    keep = ot[0] > 0
                    r = {}
                    r['Ours'] = put(
                        S, yt, predict(mo, S['yv'] * ov, on=torch.tensor(ov)), predict(mo, yt * ot, on=torch.tensor(ot))
                    )
                    z = lg(lmmse(S['A'][keep], np.concatenate([S['yv'], yt])[:, keep], S['Xr'], S['radio'], 0.3))
                    r['LMMSE'] = put(S, yt, z[: len(ov)], z[len(ov) :])
                    R.append(dict(lost=q, rep=rep, res=r))
            save(f, dict(field=name, seed=sd, rows=R))
            print(
                name,
                sd,
                [
                    (o['lost'], round(o['res']['Ours']['f1'], 3), round(o['res']['LMMSE']['f1'], 3))
                    for o in R
                    if o['rep'] == 0
                ],
                f'{time.time() - t0:.0f}s',
                flush=True,
            )
        if TASK == 'history':  # most recent part of the training period
            for q in (0.03, 0.1, 0.3):
                f = f'{OUT}/history_{name}_{q:g}_{sd}.json'
                if os.path.exists(f):
                    continue
                S = setup(name, 0.25, sd)
                t0 = time.time()
                yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
                n = int(q * len(S['Xr']))
                S['Xr'], S['yr'], S['tr'] = S['Xr'][-n:], S['yr'][-n:], S['tr'][-n:]
                S['pi'] = S['Xr'].mean(0)
                R = dict(
                    LMMSE=lin(S, yt, S['radio']),
                    MLP=one(S, MLP, yt, 'MLP')[0],
                    LDAMP=one(S, LDAMP, yt, 'LDAMP')[0],
                    Ours=one(S, Sweeper, yt)[0],
                )
                save(f, dict(field=name, seed=sd, share=q, snapshots=n, res=R))
                print(
                    name, q, n, sd, {k: round(v['f1'], 4) for k, v in R.items()}, f'{time.time() - t0:.0f}s', flush=True
                )
