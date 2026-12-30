"""python case.py MODELS OUT : two test snapshots for Fig. S1 with neighborhood groups.  Among the snapshots
with 35 to 70 devices in alarm (Bavaria: 60 to 120), the one with the median F1 score is taken"""

import sys
from queries import *

MD, OUT = sys.argv[1], sys.argv[2]
D = {}
for name, lo, hi, T in (('LA', 35, 70, 40), ('Bavaria', 60, 120, 60)):
    S = setup(name, 0.25, 0)
    m = load_ours(S, f'{MD}/{name}_25_0.pt')
    y = np.load(f'{MD}/{name}_25_0.npz')['y']
    X = S['Xt']
    k = X.sum(1)
    z = predict(m, y)
    f = f1s(z, X)
    c = np.where((k >= lo) & (k <= hi))[0]
    b = c[np.argsort(f[c])[len(c) // 2]]
    R = run_queries(m, y[b : b + 1], X[b : b + 1], S, T, 'doubt', seed=3, keep=range(T + 1))
    w = R['wrong'][:, 0]
    stop = min(int(first_exact(R['wrong'])[0]), T)
    with torch.no_grad():
        Z = [v.numpy()[0] for v in m(torch.tensor(y[b : b + 1]), allout=True)]
    _, ctr = groups(S['P'], S['M'], np.random.default_rng(1000))
    print(
        name,
        'snapshot',
        b,
        'alarms',
        int(k[b]),
        'F1 %.3f' % f[b],
        'median of candidates %.3f' % np.median(f[c]),
        len(c),
        'wrong',
        w[0],
        '->',
        w[stop],
        'after',
        stop,
    )
    D.update(
        {
            f'{name}_{a}': v
            for a, v in dict(
                P=S['P'],
                A=S['A'],
                c=ctr,
                y=y[b],
                x=X[b],
                p=np.array([R['keep'][t][0] for t in range(T + 1)]),
                asked=R['asked'][0][0, :, 0],
                wrong=w,
                stop=stop,
                rounds=np.array(Z),
                pi=S['pi'],
                f1=f[b],
                when=S['te'][b],
            ).items()
        }
    )
np.savez_compressed(f'{OUT}/case.npz', **D)
