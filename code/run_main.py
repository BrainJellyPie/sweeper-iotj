"""python run_main.py OUT NETWORKS SHARE REPETITIONS [all|core] : trains the baselines with neighborhood
groups and evaluates them with 500 test snapshots; SHARE is the number of groups per device"""

import sys, os, json, time
from common import *


def classical(S, y, which):
    A, Xr, yr, pi, rd = S['A'], S['Xr'], S['yr'], S['pi'], S['radio']
    R = {}
    R['LMMSE'] = lg(lmmse(A, y, Xr, rd, 0.3))
    W, b = logit_fit(yr, Xr, 1e-5, steps=800)
    R['Logistic'] = y @ W + b
    R['BP'] = bp(A, y, pi, rd, 100, 0.2)
    if which == 'all':
        R['BoxLS'] = lg(box_ls(A, y, 0.2))
        R['GAMP'] = gamp(A, y, pi, rd, 100, 0.3)
        R['kNN'] = knn(y, yr, Xr, rd, 10)
    return R


if __name__ == '__main__':
    OUT, FL, FR, SD = sys.argv[1], sys.argv[2].split(','), float(sys.argv[3]), sys.argv[4]
    SET = sys.argv[5] if len(sys.argv) > 5 else 'all'
    os.makedirs(OUT, exist_ok=True)
    a, b = map(int, SD.split('-'))
    for sd in range(a, b + 1):
        for name in FL:
            f = f'{OUT}/{name}_{int(FR * 100)}_{sd}'
            if os.path.exists(f + '.json'):
                continue
            S = setup(name, FR, sd)
            t0 = time.time()
            yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
            yv = S['yv']
            Z, T = {}, {}
            nv = len(yv)
            C = classical(S, np.concatenate([yv, yt]), SET)
            for k, z in C.items():
                Z[k] = (z[:nv], z[nv:])
            T['classical'] = time.time() - t0
            for nm in (NETS if SET == 'all' else ('MLP', 'LDAMP', 'GNN')):
                t = time.time()
                m = train(S, NETS[nm], lr=LR[nm], combine=0.5, P_=S['P'])
                Z[nm] = (predict(m, yv), predict(m, yt))
                T[nm] = time.time() - t
            R = {}
            per = {}
            for k, (zv, zt) in Z.items():
                th = tune(zv, S['Xv'])
                s = score(zt, S['Xt'], th)
                s0 = score(zt, S['Xt'], 0.0)
                R[k] = dict(
                    f1=s[0],
                    ap=s[1],
                    wrong=s[2],
                    solved=s[3],
                    f1_half=s0[0],
                    wrong_half=s0[2],
                    th=th,
                    sec=round(T.get(k, 0), 1),
                )
                per[k] = f1s(zt, S['Xt'], th).astype('f4')
            np.savez_compressed(
                f + '.npz',
                y=yt,
                te=S['te'],
                **{'f1_' + k: v for k, v in per.items()},
                **{'z_' + k: Z[k][1].astype('f2') for k in Z},
            )
            json.dump(dict(field=name, frac=FR, seed=sd, N=S['N'], M=S['M'], res=R), open(f + '.json', 'w'))
            o = sorted(((v['f1'], k) for k, v in R.items()), reverse=True)[:3]
            print(
                f"{name} {FR} s{sd} " + ' '.join(f'{k} {v:.4f}' for v, k in o) + f" | {time.time() - t0:.0f}s",
                flush=True,
            )
