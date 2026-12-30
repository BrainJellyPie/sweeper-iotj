"""Paired differences between SWEEPER and the baselines with 95 % intervals (Tables III, S-V, S-VI, S-VII,
S-X, S-XI); writes runs/one/intervals.json.
The repetitions and the blocks of consecutive snapshots are resampled.  Kinds: clear and weak signal with one
receiver, local for neighborhood groups
"""

from base import *

ROW = ['GNN', 'NEBP', 'LDAMP', 'NeuralBP', 'MLP', 'LISTA', 'LMMSE', 'Logistic', 'Former', 'BP', 'GAMP', 'kNN', 'BoxLS']
OWN = ('Ours', 'PairBP')  # decoders of runs/main; SWEEPER with the neural and with the Ising prior
FD = {n: field(n) for n in FIELDS}
BLOCK = {
    n: (FD[n]['day'] * (14 if n in ('Bavaria', 'EastGermany') else 1) if n[0] != 'T' else 60) for n in FIELDS
}  # one day (roads), two weeks (rivers), one hour (telecommunication)
FILES = dict(clear=('clear', 'clear2', 'ising_clear'), weak=('weak2', 'ising_weak'), local=('ising_local',))
SIZE = [4, 8, 20, 60, 10**6]


def load(n, kind):
    """test snapshots; decoder -> repetition -> F1 score of each snapshot; decoder -> mean number of
    errors in each repetition"""
    te = setup(n, 0.25, 0)['te']
    F, W = {}, {}
    if kind == 'local':
        for sd in (0, 1, 2):
            for d, keys in (('ours', ('Ours',)), ('main', ROW)):
                f = f'{RUNS}/{d}/{n}_25_{sd}'
                a, r = np.load(f + '.npz'), J(f + '.json')['res']
                for k in keys:
                    F.setdefault(k, {})[sd] = a['f1_' + k]
                    W.setdefault(k, []).append(r[k]['wrong'])
    for p in FILES[kind]:
        for q in G(f'{p}_{n}_*.json'):
            for k, v in J(q).items():
                if isinstance(v, dict) and 'per' in v and not k.endswith('_0.1'):
                    a = k.split('_')[0]
                    F.setdefault(a, {})[int(q.split('_')[-1][:-5])] = np.array(v['per'])
                    W.setdefault(a, []).append(v['wrong'])
    return te, F, W


def bootstrap(n, te, a, b, sub=None, B=4000, seed=5):
    """resampled mean differences (points) between two decoders"""
    reps = sorted(set(a) & set(b))
    a, b = np.stack([a[i] for i in reps]), np.stack([b[i] for i in reps])
    r = np.random.default_rng(seed)
    s = np.ones(len(te), bool) if sub is None else sub
    u, ix = np.unique(te // BLOCK[n], return_inverse=True)
    nb, R = len(u), len(a)
    cnt = np.bincount(ix, s, minlength=nb)
    w = r.multinomial(nb, np.ones(nb) / nb, B)
    rep = r.multinomial(R, np.ones(R) / R, B) / R
    den = np.maximum(w @ cnt, 1e-9)
    return (
        100
        * ((w @ np.stack([np.bincount(ix, (a[q] - b[q]) * s, minlength=nb) for q in range(R)]).T) * rep).sum(1)
        / den
    )


q = lambda d: [round(float(d.mean()), 2)] + [round(float(v), 2) for v in np.quantile(d, [0.025, 0.975])]
if __name__ == '__main__':
    OUT = {}
    for kind in FILES:
        pool, big = {}, {}
        print('==', kind)
        for n in FIELDS:
            te, F, W = load(n, kind)
            k = FD[n]['X'][te].sum(1)
            base = [d for d in F if d not in OWN and d != 'Average']
            m = lambda d, s=slice(None): 100 * float(np.mean([v[s].mean() for v in F[d].values()]))
            best = max(base, key=m)
            row = OUT[f'{kind}_{n}'] = dict(
                f1={d: round(m(d), 4) for d in F},
                std={d: round(float(np.std([100 * v.mean() for v in F[d].values()], ddof=1)), 2) for d in F},
                errors={d: round(float(np.mean(W[d])), 2) for d in W},
                errors_std={d: round(float(np.std(W[d], ddof=1)), 2) if len(W[d]) > 1 else None for d in W},
                best=best,
                gain=q(bootstrap(n, te, F['Ours'], F[best])),
            )
            if 'Average' in F:
                row['gain over the average'] = q(bootstrap(n, te, F['Ours'], F['Average']))
            row['size'] = {
                d: [
                    round(m(d, (k >= a) & (k < b)), 1) if ((k >= a) & (k < b)).any() else None
                    for a, b in zip(SIZE[:-1], SIZE[1:])
                ]
                for d in F
            }
            row['snapshots'] = [int(((k >= a) & (k < b)).sum()) for a, b in zip(SIZE[:-1], SIZE[1:])]
            print(
                n,
                {a: b for a, b in row.items() if a not in ('size', 'std', 'f1')},
                {d: round(v, 1) for d, v in row['f1'].items()},
            )
            for d in F:
                if d == 'Ours':
                    continue
                pool.setdefault(d, []).append(bootstrap(n, te, F['Ours'], F[d]))
                if (k >= 20).sum() >= 14:
                    big.setdefault(d, []).append(bootstrap(n, te, F['Ours'], F[d], k >= 20))
        OUT[kind + '_pool'] = {d: q(np.mean(v, 0)) for d, v in pool.items() if len(v) == 6}
        OUT[kind + '_large'] = {d: q(np.mean(v, 0)) for d, v in big.items() if len(v) == max(map(len, big.values()))}
        OUT[kind + '_mean'] = {
            d: round(float(np.mean([OUT[f'{kind}_{n}']['f1'][d] for n in FIELDS])), 4) for d in OUT[f'{kind}_LA']['f1']
        }
        print('mean', OUT[kind + '_mean'])
        print('mean gain', OUT[kind + '_pool'])
        print('at least 20 devices in alarm', OUT[kind + '_large'])
    json.dump(OUT, open(f'{ONE}/intervals.json', 'w'))
