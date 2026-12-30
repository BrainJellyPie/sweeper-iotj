"""Slots and time of the protocols with one receiver and a weak signal (Tables S-XXVII, S-XXIX, S-XXX and
Table IV, Fig. 6(a) and (b)); writes runs/one/times.json.
Needs the results of the tasks weak, short32, short16, queries_only and polling"""

from base import *
import protocol as pr
import queries as aq
from tasks import energy_test

SY = 8e-3
BEACON = 64 * SY
CLASSES = [
    0,
    2,
    4,
    8,
    16,
    32,
    64,
    100.1,
]  # ms per symbol at 125 kHz, beacon of a query in ms, classes of the share of devices in alarm in %
F = {n: field(n) for n in FIELDS}
SETS = {}
for n in FIELDS:
    te = setup(n, 0.25, 0)['te']
    SETS[n] = F[n]['X'][te[study(te)]].astype(int)
RATE = {n: np.clip(F[n]['X'][F[n]['tr']].mean(0), 0.002, 0.998) for n in FIELDS}
SRC = {
    n: [('S128', f, '0.25', 128) for f in G(f'weak_{n}_*.json')]
    + [('S32', f'{ONE}/short32_{n}_0.json', '32', 32), ('S16', f'{ONE}/short16_{n}_0.json', '16', 16)]
    for n in FIELDS
}
CONFIG = (
    ('0.1', 0.1, 'f1'),
    ('1.0', 1.0, 'f1'),
    ('two', 0.1, 'two'),
)  # guard time in ms and target: F1 score of 90 %, or at most 2 % of the devices with a wrong state


def reached(v, N, goal):
    """number of queries until the target is reached, and the snapshots that miss it"""
    f, w = np.array(v['f1']), np.array(v['wrong'])
    h = f >= 0.9 - 1e-9 if goal == 'f1' else w <= 0.02 * N
    a = h.any(0)
    return np.where(a, h.argmax(0), len(f) - 1), ~a


def complete(n, i, goal, r, rad, llr):
    """polls each device once and then the least certain one until the target is reached; returns the
    number of repeated polls"""
    x = SETS[n][i]
    N = len(x)
    z = np.log(RATE[n] / (1 - RATE[n])) + llr(aq.measure(x, r, rad))
    t = 0
    good = lambda: (
        (2 * ((z > 0) & (x > 0)).sum() / ((z > 0).sum() + x.sum()) >= 0.9 - 1e-9)
        if goal == 'f1'
        else ((z > 0) != (x > 0)).sum() <= 0.02 * N
    )
    while not good():
        j = np.argmin(np.abs(z))
        z[j] += llr(aq.measure(np.array([x[j]]), r, rad))[0]
        t += 1
    return t


AGAIN = {}  # repeated polls of the snapshots that miss the target after 120 queries, 20 simulations each
for L in (16, 32, 128):
    r = np.random.default_rng(100 + L)
    rad, llr = energy_test(L, r)
    for goal in ('f1', 'two'):
        for n in FIELDS:
            for p, f, key, l in SRC[n]:
                if l != L:
                    continue
                v = J(f)[key]
                miss = reached(v, v['N'], goal)[1]
                AGAIN[f, L, goal] = {
                    int(i): [complete(n, i, goal, r, rad, llr) for _ in range(20)] for i in np.where(miss)[0]
                }


def sweeper(L, goal, guard):
    """network, share of devices in alarm, N, time in ms, slots and completion by polling for each snapshot"""
    R = []
    for n in FIELDS:
        for p, f, key, l in SRC[n]:
            if l != L:
                continue
            v = J(f)[key]
            N, M, k = v['N'], v['M'], np.array(v['k'])
            q, m = reached(v, N, goal)
            t = np.array([np.mean(AGAIN[f, L, goal][i]) if m[i] else 0.0 for i in range(len(k))])
            ms = M * (L * SY + guard) + (q + t) * (L * SY + BEACON + 2 * guard) + m * N * (L * SY + guard)
            R += [(n, 100 * k[i] / N, N, ms[i], M + q[i] + t[i] + m[i] * N, bool(m[i])) for i in range(len(k))]
    return R


def others(goal, guard):
    """queries without a counting phase, polling and coded ALOHA"""
    R = {p: [] for p in ('queries', 'random queries', 'poll energy', 'poll sequence', 'coded 12', 'coded 4')}
    rng = np.random.default_rng(3)
    for n in FIELDS:
        d = J(f'{ONE}/queries_only_{n}_0.json')
        k = np.array(d['k']).astype(int)
        N = d['N']
        for rule, p in (('doubt', 'queries'), ('random', 'random queries')):
            q, _ = reached(d[rule], N, goal)
            b = rule == 'doubt'
            R[p] += [
                (n, 100 * k[i] / N, N, q[i] * (128 * SY + guard + b * (BEACON + guard)), q[i], False)
                for i in range(len(k))
            ]
        for kk in k:
            need = int(np.ceil(0.9 / 1.1 * kk)) if goal == 'f1' else max(kk - int(0.02 * N), 0)
            pos = int(np.sort(rng.permutation(N)[:kk])[need - 1] + 1) if need else 0
            c = pr.irsa(kk, rng, need) if need else 0
            for p, t, s in (
                ('poll energy', 128 * SY, pos),
                ('poll sequence', 40 * SY, pos),
                ('coded 12', 224 * SY, c),
                ('coded 4', 96 * SY, c),
            ):
                R[p].append((n, 100 * kk / N, N, s * (t + guard), s, False))
    return R


def crossover(nets, L, t, runs=20):
    """share of devices in alarm above which SWEEPER is faster than coded ALOHA with packets of t symbols;
    mean times smoothed over the logarithm of the share"""
    b = np.array([(r[1], 100 * r[3] / r[2]) for r in sweeper(L, 'f1', 0.1) if r[0] in nets])
    a = []
    for n in nets:
        N = len(F[n]['P'])
        for kk in SETS[n].sum(1):
            need = int(np.ceil(0.9 / 1.1 * kk))
            a.append(
                (
                    100 * kk / N,
                    100
                    * np.mean([pr.irsa(kk, np.random.default_rng([s, kk]), need) for s in range(runs)])
                    * (t * SY + 0.1)
                    / N,
                )
            )
    a = np.array(a)
    g = np.geomspace(max(1.0, np.quantile(a[:, 0], 0.02)), min(80, np.quantile(a[:, 0], 0.98)), 160)
    sm = lambda z: np.array([np.average(z[:, 1], weights=np.exp(-0.5 * (np.log(z[:, 0] / x) / 0.15) ** 2)) for x in g])
    s = sm(a) > sm(b)
    return float(g[min(np.where(~s)[0].max() + 1 if (~s).any() else 0, len(g) - 1)])


def polling_times():
    """polling with simulated decisions for several slot lengths, guard time 0.1 ms: mean and 95th
    percentile"""
    out = {}
    for n in FIELDS:
        d = J(f'{ONE}/polling_{n}_0.json')
        for L, T in d['T'].items():
            first, again = np.array(T).T
            u = int(L) * SY + 0.1
            ms = first * u + again * (u + BEACON + 0.1)
            out.setdefault(L, {})[n] = [float(ms.mean()), float(np.quantile(ms, 0.95))]
    return out


if __name__ == '__main__':
    OUT = {}
    for key, guard, goal in CONFIG:
        R = {**{f'S{L}': sweeper(L, goal, guard) for L in (128, 32, 16)}, **others(goal, guard)}
        o = OUT[key] = {}
        cls = lambda R, j: [
            round(float(np.mean([100 * r[j] / r[2] for r in R if a <= r[1] < b])), 1)
            for a, b in zip(CLASSES[:-1], CLASSES[1:])
        ]
        per = lambda R, fn: [round(float(fn([r[3] for r in R if r[0] == n])), 1) for n in FIELDS]
        o['slots per 100'] = {p: cls(v, 4) for p, v in R.items()}
        o['ms per 100'] = {p: cls(v, 3) for p, v in R.items()}
        o['mean ms'] = {p: per(v, np.mean) for p, v in R.items()}
        o['p95 ms'] = {p: per(v, lambda z: np.quantile(z, 0.95)) for p, v in R.items()}
        o['completed by polling'] = {
            p: [int(sum(r[5] for r in v if a <= r[1] < b)) for a, b in zip(CLASSES[:-1], CLASSES[1:])]
            for p, v in R.items()
            if p[0] == 'S'
        }
        for q in o:
            print('==', key, q)
            [print('  ', p.ljust(15), v) for p, v in o[q].items()]
    k = [r for r in others('f1', 0.1)['poll energy']]
    OUT['snapshots per class'] = [sum(1 for r in k if a <= r[1] < b) for a, b in zip(CLASSES[:-1], CLASSES[1:])]
    OUT['mean share'] = [float(np.mean([r[1] for r in k if a <= r[1] < b])) for a, b in zip(CLASSES[:-1], CLASSES[1:])]
    OUT['crossover'] = {
        nm: {n: round(crossover([n], L, t), 1) for n in STATIONS}
        for nm, L, t in (('S128, 12 bytes', 128, 224), ('S32, 4 bytes', 32, 96))
    }
    OUT['polling'] = polling_times()
    OUT['strong error'] = {}
    for n in ('LA', 'Bavaria'):
        v = J(f'{ONE}/strong_error_{n}_0.json')['0.25']
        q, m = reached(v, v['N'], 'f1')
        OUT['strong error'][n] = float(
            (v['M'] * (128 * SY + 0.1) + q * (128 * SY + BEACON + 0.2) + m * v['N'] * (128 * SY + 0.1)).mean()
        )
    for q in ('snapshots per class', 'mean share', 'crossover', 'polling', 'strong error'):
        print(q, OUT[q])
    json.dump(OUT, open(f'{ONE}/times.json', 'w'))
