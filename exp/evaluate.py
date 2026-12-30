"""Evaluations of the stored models with one receiver; writes runs/one/evaluate.json and the examples of Fig.
3.  Needs the results of `clear` and `ising_clear` (tasks.py) and of code/run_ours.py"""

from collections import Counter as Count
from scipy.spatial import cKDTree

from base import *
import protocol as pr
import queries as aq
from fields import gaps
from ising import pair_fit, Pair, run

O = {}
sg = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def steps(n, sd):
    """F1 score after each step of count inference and of BP alone (threshold one half), groups, largest
    events; one example of an event for Fig. 3"""
    S, m = stored('clear', n, sd)
    y = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
    X = S['Xt']
    A = S['A']
    with torch.no_grad():
        T = [
            np.concatenate(v)
            for v in zip(
                *[[u.numpy() for u in m(torch.tensor(y[i : i + 250]), allout=True)] for i in range(0, len(y), 250)]
            )
        ]
    same = [tuple(np.where(A[:, i])[0]) for i in range(S['N'])]
    c = Count(same)
    k = X.sum(1)
    past = S['Xr'].sum(1)
    zb = bp(A, y, S['pi'], S['radio'], 100, 0.2)
    r = dict(
        f1=[100 * float(f1s(z, X).mean()) for z in T],
        bp=100 * float(f1s(zb, X).mean()),
        shared=float(np.mean([len(s) == 0 or c[s] > 1 for s in same])),
        slots_per_device=[int(A.sum(0).min()), float(A.sum(0).mean()), int(A.sum(0).max())],
        largest_past=int(past.max()),
        largest_test=int(k.max()),
    )
    if sd == 0 and n in (
        'LA',
        'Bavaria',
    ):  # median F1 score among the snapshots with 35 to 70 (Bavaria: 60 to 120) devices in alarm
        lo, hi = (35, 70) if n == 'LA' else (60, 120)
        f = f1s(T[-1], X)
        ix = np.where((k >= lo) & (k <= hi))[0]
        z = bp(A, y[ix], S['pi'], S['radio'], 100, 0.2)
        j = ix[np.argsort(f[ix])[len(ix) // 2]]
        EXAMPLE.update(
            {
                f'{n}_{a}': v
                for a, v in dict(
                    P=S['P'], x=X[j], y=y[j], c=A @ X[j], last=sg(T[-1][j]), bp=sg(z[list(ix).index(j)])
                ).items()
            }
        )
    return r


def errors(n, sd):
    """where errors lie, new alarms, and snapshots with fewer than four devices in alarm"""
    S, m = stored('clear', n, sd)
    F = S['F']
    y = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
    th = tune(predict(m, S['yv']), S['Xv'])
    h = predict(m, y) > th
    X = S['Xt'] > 0
    W = h != X
    near = cKDTree(S['P']).query(S['P'], 5)[1][:, 1:]
    edge = (X[:, near] != X[:, :, None]).any(2)
    new = X & (F['X'][S['te'] - 1] == 0)
    r = dict(
        errors_at_edge=float(edge[W].mean()),
        devices_at_edge=float(edge.mean()),
        new_found=float((h & new).sum() / new.sum()),
    )
    q = F['quiet']
    q = q[np.linspace(0, len(q) - 1, min(400, len(q))).astype(int)] if len(q) else q
    if len(q) > 20:
        Xq = F['X'][q]
        z = predict(m, S['wave'](Xq, np.random.default_rng(700 + sd))) > th
        r['quiet'] = dict(
            n=len(q), false=float((z & (Xq == 0)).sum(1).mean()), missed=float((~z & (Xq > 0)).sum(1).mean())
        )
    return r


def corrected(n, sd):
    """neighborhood groups: devices corrected by 20 queries, share of them without a query of their own"""
    S = setup(n, 0.25, sd)
    f = f'{RUNS}/ours/{n}_25_{sd}'
    m = load_ours(S, f + '.pt')
    ix = study(S['te'])
    X = S['Xt'][ix]
    a = aq.run_queries(m, np.load(f + '.npz')['y'][ix], X, S, 20, keep=(0, 20))
    w0, w1 = (a['keep'][0] > 0.5) != X, (a['keep'][20] > 0.5) != X
    Q = np.zeros_like(X, bool)
    Q[np.arange(len(ix))[:, None], a['asked'][0][..., 0]] = True
    return [float(v.sum(1).mean()) for v in (w0 & ~w1, w0 & ~w1 & ~Q, ~w0 & w1)]


def changes(rng):
    """changes of the states from one snapshot to the next in the whole test period, without the intervals
    at gaps of the road data, and the time of coded ALOHA (12 bytes) until 82 % of the changes are known,
    20 simulations each"""
    for n in FIELDS:
        F = field(n)
        X = F['X'].astype(int)
        T = len(X)
        t = np.arange(int(np.ceil(0.7 * T + (F['day'] if n[0] != 'T' else 60))) + 1, T)
        if n in ('LA', 'Bay'):
            g = gaps(n)
            t = t[~(g[t] | g[t - 1])]
        ch, new = (X[t] != X[t - 1]).sum(1), (X[t] > X[t - 1]).sum(1)
        ms = {
            int(k): [
                pr.irsa(int(k), rng, int(np.ceil(0.9 / 1.1 * k))) * (224 * 8e-3 + 0.1) if k else 0.0 for _ in range(20)
            ]
            for k in np.unique(ch)
        }
        ms = np.array([ms[int(k)] for k in ch])
        O[f'changes_{n}'] = dict(
            intervals=len(t),
            median=float(np.median(ch)),
            p99=float(np.quantile(ch, 0.99)),
            most_new=int(new.max()),
            ms_mean=float(ms.mean()),
            ms_p99=float(np.quantile(ms, 0.99)),
        )
        print(n, O[f'changes_{n}'], flush=True)


def second_evaluation(n='EastGermany'):
    """500 test snapshots that no other evaluation uses, new measurements"""
    F = field(n)
    used = set(setup(n, 0.25, 0)['te'].tolist())
    rest = np.array([t for t in F['te'] if t not in used])
    ix = rest[np.sort(np.random.default_rng(77).choice(len(rest), 500, replace=False))]
    X = F['X'][ix]
    R = []
    for sd in (0, 1):
        S, m = stored('clear', n, sd)
        y = S['wave'](X, np.random.default_rng(8000 + sd))
        Y = np.concatenate([S['yv'], y])
        nv = len(S['yv'])
        r = {}

        def add(k, zv, zt):
            r[k] = [100 * float(f1s(zt, X, (th := tune(zv, S['Xv']))).mean()), float(((zt > th) != X).sum(1).mean())]

        add('Ours', predict(m, S['yv']), predict(m, y))
        z = bp(S['A'], Y, S['pi'], S['radio'], 100, 0.2)
        add('BP', z[:nv], z[nv:])
        o = J(f'{ONE}/ising_clear_{n}_{sd}.json')
        z = run(S['A'], Y, Pair(*pair_fit(S['Xr'], o['l2'], o['K'])), S['radio'])
        add('PairBP', z[:nv], z[nv:])
        for k in ('GNN', 'LDAMP'):
            d = fitted(S, k)
            add(k, predict(d, S['yv']), predict(d, y))
        R.append(r)
    O['second_evaluation'] = {k: np.mean([r[k] for r in R], 0).tolist() for k in R[0]}
    print('second evaluation', O['second_evaluation'], flush=True)


if __name__ == '__main__':
    EXAMPLE = {}
    for n in FIELDS:
        for sd in (0, 1):
            O[f'{n}_{sd}'] = {**steps(n, sd), **errors(n, sd)}
            print(n, sd, O[f'{n}_{sd}'], flush=True)
    for n in STATIONS:
        O[f'corrected_{n}'] = np.mean([corrected(n, sd) for sd in (0, 1)], 0).tolist()
        print(
            n, 'corrected, without a query of their own, newly incorrect', np.round(O[f'corrected_{n}'], 2), flush=True
        )
    changes(np.random.default_rng(3))
    second_evaluation()
    json.dump(O, open(f'{ONE}/evaluate.json', 'w'))
    np.savez_compressed(f'{ONE}/example.npz', **EXAMPLE)
