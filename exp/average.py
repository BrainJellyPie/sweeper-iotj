"""Average of two baselines with neighborhood groups whose weight and threshold are chosen with the test
snapshots, which favors the average (Section S-VI).  Needs runs/main and runs/ours"""

from base import *

top = lambda z, X: max(float(f1s(z, X, t).mean()) for t in np.arange(-3, 2.01, 0.1))
R = {}
for n in FIELDS:
    rows = []
    for sd in (0, 1, 2):
        a, o = np.load(f'{RUNS}/main/{n}_25_{sd}.npz'), np.load(f'{RUNS}/ours/{n}_25_{sd}.npz')
        X = field(n)['X'][a['te']]
        Z = {k: a['z_' + k].astype('f4') for k in ('GNN', 'LDAMP')}
        rows.append(
            (
                float(o['f1_Ours'].mean()),
                max(top((1 - w) * Z['GNN'] + w * Z['LDAMP'], X) for w in np.arange(0.1, 0.95, 0.1)),
            )
        )
    R[n] = 100 * np.mean(rows, 0)
    print(n, 'SWEEPER, average of the GNN and learned AMP', R[n].round(1), flush=True)
print('mean', np.mean(list(R.values()), 0).round(1))
