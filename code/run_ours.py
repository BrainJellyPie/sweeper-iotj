"""python run_ours.py OUT NETWORKS SHARE REPETITIONS : trains SWEEPER with the neural prior for the same
groups and test measurements as run_main.py and stores the models"""

import sys, os, json, time
from common import *

if __name__ == '__main__':
    OUT, FL, FR, (a, b) = sys.argv[1], sys.argv[2].split(','), float(sys.argv[3]), map(int, sys.argv[4].split('-'))
    os.makedirs(OUT, exist_ok=True)
    for sd in range(a, b + 1):
        for name in FL:
            f = f'{OUT}/{name}_{int(FR * 100)}_{sd}'
            if os.path.exists(f + '.json'):
                continue
            S = setup(name, FR, sd)
            t0 = time.time()
            yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
            m = train(S, Sweeper)
            zv, zt = predict(m, S['yv']), predict(m, yt)
            th = tune(zv, S['Xv'])
            v, s, s0 = score(zv, S['Xv'], th), score(zt, S['Xt'], th), score(zt, S['Xt'], 0.0)
            sec = round(time.time() - t0, 1)
            torch.save(dict(state=m.state_dict(), A=S['A'], pi=S['pi']), f + '.pt')
            np.savez_compressed(
                f + '.npz', y=yt, te=S['te'], f1_Ours=f1s(zt, S['Xt'], th).astype('f4'), z_Ours=zt.astype('f2')
            )
            json.dump(
                dict(
                    field=name,
                    frac=FR,
                    seed=sd,
                    N=S['N'],
                    M=S['M'],
                    res=dict(
                        Ours=dict(
                            f1=s[0],
                            ap=s[1],
                            wrong=s[2],
                            solved=s[3],
                            f1_half=s0[0],
                            wrong_half=s0[2],
                            th=th,
                            sec=sec,
                            val_f1=v[0],
                            val_ap=v[1],
                        )
                    ),
                ),
                open(f + '.json', 'w'),
            )
            print(
                f'{name:12s} {FR} s{sd} validation F1 {v[0]:.4f} AP {v[1]:.4f} | test F1 {s[0]:.4f} AP {s[1]:.4f} {sec:.0f}s',
                flush=True,
            )
