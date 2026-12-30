"""Prints the values behind the tables of the article and of the supplement from the stored results; writes
runs/tables.txt"""

from base import *

I, E, T, SP = (J(f'{ONE}/{f}.json') for f in ('intervals', 'evaluate', 'times', 'splitting'))
TWO = ('LA', 'Bavaria')
OUTPUT = open(f'{RUNS}/tables.txt', 'w')
NAME = dict(
    Ours='SWEEPER, neural prior',
    PairBP='SWEEPER, Ising prior',
    GNN='Bipartite GNN',
    NeuralBP='Neural BP',
    NEBP='Neural-enhanced BP',
    BP='Belief propagation',
    LDAMP='Learned AMP',
    MLP='Deep QGT',
    LMMSE='LMMSE',
    LISTA='LISTA',
    Former='Transformer',
    Logistic='Logistic regression',
    GAMP='GAMP',
    kNN='Nearest snapshots',
    BoxLS='LASSO in [0, 1]',
    Average='Average of two baselines',
)
SEVEN = ['GNN', 'NeuralBP', 'NEBP', 'BP', 'LDAMP', 'MLP', 'LMMSE']
ALL = SEVEN + ['LISTA', 'Logistic', 'Former', 'GAMP', 'kNN', 'BoxLS']


def out(*a):
    print(*a)
    print(*a, file=OUTPUT)


def head(s):
    out(f'\n## {s}')


def row(name, v, d=1):
    out(
        str(NAME.get(name, name)).ljust(46)
        + ' '.join(('n/a' if x is None or x != x else f'{x:.{d}f}').rjust(7) for x in v)
    )


one = lambda task, n, sd=0: J(f'{ONE}/{task}_{n}_{sd}.json')
mean6 = lambda v: list(v) + [np.mean(v)]
base = lambda n, k, s: J(f'{RUNS}/{"ours" if k == "Ours" else "main"}/{n}_25_{s}.json')['res'][k]['f1'] * 100

head(
    'Table II: devices, groups, snapshots of the training and test period, devices in alarm per test snapshot (median, largest)'
)
for n in FIELDS:
    F = field(n)
    k = F['X'][setup(n, 0.25, 0)['te']].sum(1)
    row(n, [F['N'], int(0.25 * F['N']), len(F['tr']), len(F['te']), np.median(k), k.max()], 0)
for kind, t in (('clear', 'Tables III and S-IV: clear signal'), ('weak', 'Tables III and S-VII: weak signal')):
    head(f'{t}, one receiver, F1 score (%), mean of the networks in the last column')
    for k in ['Ours', 'PairBP'] + SEVEN + ['Average'] * (kind == 'weak'):
        row(k, mean6([I[f'{kind}_{n}']['f1'][k] for n in FIELDS]))
    head('... errors per snapshot')
    [row(k, mean6([I[f'{kind}_{n}']['errors'][k] for n in FIELDS])) for k in ['Ours', 'PairBP'] + SEVEN]
    head('... gain of the neural prior over the best baseline, lower and upper limit')
    out('best baseline', [I[f'{kind}_{n}']['best'] for n in FIELDS])
    [row(s, [I[f'{kind}_{n}']['gain'][i] for n in FIELDS]) for i, s in enumerate(('gain', 'lower', 'upper'))]
row('gain over the average of two baselines', mean6([I[f'weak_{n}']['gain over the average'][0] for n in FIELDS]))
[row(s, [I[f'weak_{n}']['gain over the average'][i] for n in FIELDS]) for i, s in ((1, 'lower'), (2, 'upper'))]
head('Table S-IV: 10 groups per 100 devices, F1 score (%)')
[
    row(k, mean6([{**one('clear', n), **one('clear2', n)}[f'{k}_0.1']['f1'] for n in FIELDS]))
    for k in ('Ours', 'GNN', 'LDAMP', 'MLP', 'BP', 'LMMSE')
]
head('Table S-VII: 32 symbols per slot, F1 score (%)')
row('Ours', mean6([one('short32', n)['32']['first']['f1'] for n in FIELDS]))
head('Table S-III: other learning rates in Bavaria, factor, validation and test F1 score (%)')
R = one('rates', 'Bavaria')
C = {**one('clear', 'Bavaria'), **one('clear2', 'Bavaria')}
for k in ('GNN', 'NeuralBP', 'LDAMP', 'MLP'):
    [
        row(f'{NAME[k]}, {LR[k] * f:.2g}', [v['val'], v['f1']])
        for f, v in sorted(
            [(float(q.split('_')[1]), v) for q, v in R.items() if q.startswith(k + '_')] + [(1.0, C[k + '_0.25'])]
        )
    ]
for kind, t in (('clear', 'Table S-V: randomized groups'), ('local', 'Table S-X: neighborhood groups')):
    head(
        f'{t}, mean gain over each decoder with interval, all snapshots and snapshots with at least 20 devices in alarm'
    )
    [row(k, I[kind + '_pool'][k] + I[kind + '_large'][k]) for k in I[kind + '_pool']]
for kind, t in (('clear', 'Table S-VI: randomized groups'), ('local', 'Table S-XI: neighborhood groups')):
    head(f'{t}, F1 score (%) for 4-7, 8-19, 20-59 and 60 or more devices in alarm')
    for n in FIELDS:
        out(n, 'snapshots', I[f'{kind}_{n}']['snapshots'])
        [row(k, I[f'{kind}_{n}']['size'][k]) for k in ['Ours', 'PairBP'] + SEVEN]
head('Tables S-VIII and S-IX: neighborhood groups, F1 score (%), standard deviation, errors, standard deviation')
for q in ('f1', 'std', 'errors', 'errors_std'):
    [row(k, mean6([I[f'local_{n}'][q][k] for n in FIELDS])) for k in ['Ours', 'PairBP'] + ALL]
[
    row(s, [I[f'local_{n}']['gain'][i] for n in FIELDS])
    for i, s in enumerate(('gain over the best baseline', 'lower', 'upper'))
]
head('Table S-XII: common power control error (dB), F1 score (%)')
R = {n: one('common', n) for n in STATIONS}
row('trained with independent errors', [R[n]['unchanged']['f1'] for n in STATIONS])
[row(f'assumed noise level {b:+} dB', [R[n][f'noise{b}'] for n in STATIONS]) for b in (-0.5, 0.5)]
for e in (1.0, 3.0):
    [
        row(f'{NAME[k]}, {e:g} dB', [R[n][f'{k}_{e}']['f1'] if f'{k}_{e}' in R[n] else None for n in STATIONS])
        for k in ('Ours', 'PairBP', 'GNN', 'LDAMP', 'BP')
    ]
head('Table S-XIII: cells of at most 60 devices, F1 score (%)')
R = {n: one('cell', n) for n in STATIONS}
[row(k, [R[n][k]['f1'] for n in STATIONS]) for k in ('Ours', 'GNN', 'LDAMP')]
row('number of cells', [R[n]['cells'] for n in STATIONS], 0)
row('errors', [R[n]['Ours']['wrong'] for n in STATIONS])
head('Table S-XIV: 10 and 40 receivers per 100 devices, F1 score (%)')
for fr in (10, 40):
    [
        row(
            k,
            mean6(
                [
                    np.mean(
                        [
                            J(f'{RUNS}/{"dours" if k == "Ours" else "density"}/{n}_{fr}_{s}.json')['res'][k]['f1']
                            for s in (0, 1)
                        ]
                    )
                    * 100
                    for n in FIELDS
                ]
            ),
        )
        for k in ('Ours', 'GNN', 'LDAMP', 'MLP', 'LMMSE', 'Logistic', 'BP')
    ]
MS = ('Ours', 'GNN', 'LDAMP', 'MLP', 'LMMSE')
ex = lambda p, k: np.mean([J(f)['res'][k]['f1'] for f in sorted(glob.glob(f'{RUNS}/extra/{p}_[01].json'))]) * 100
head(f'Table S-XV: other radio conditions, F1 score (%), {MS} in LA and Bavaria')
row('reference', [np.mean([base(n, k, s) for s in (0, 1)]) for n in TWO for k in MS])
[
    row(c, [ex(f'radio_{n}_{c}', k) for n in TWO for k in MS])
    for c in ('L32', 'L128', 'L2048', 'err0', 'err2', 'err3', 'snr0')
]
KS = ('Ours', 'Ising', 'Ising, known condition', 'GNN', 'LDAMP', 'MLP', 'BP')
head(f'Table S-XVI: impairments, one receiver, F1 score (%), {KS} in LA and Bavaria')
A = {
    n: [
        {
            **a['f1'],
            'Ising': b['f1']['PairBP'],
            'BP': b['f1']['BP'],
            'Ising, known condition': c['f1'],
            'cond': a['cond'],
        }
        for a, b, c in zip(one('impaired', n), one('ising_impaired', n), one('ising_known', n))
    ]
    for n in TWO
}
[row(a['cond'], [q[k] for q in (a, b) for k in KS]) for a, b in zip(A['LA'], A['Bavaria'])]
head(f'Table S-XVII: impairments, neighborhood groups, F1 score (%), {MS} in LA and Bavaria')
[
    row(a['cond'], [q['f1'][k] for q in (a, b) for k in MS])
    for a, b in zip(one('impaired_local', 'LA'), one('impaired_local', 'Bavaria'))
]
head(f'Table S-XVIII: receiver outages, F1 score (%), {MS} in LA and Bavaria')
a = {n: [J(f'{RUNS}/extra/lost_{n}_{s}.json')['rows'] for s in (0, 1)] for n in TWO}
b = {n: [one('outages', n, s) for s in (0, 1)] for n in TWO}
for i, q in enumerate((0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
    row(
        f'{q:.0%}',
        [
            (
                np.mean([v[k][i] for v in b[n]])
                if k in ('GNN', 'LDAMP', 'MLP')
                else 100 * np.mean([np.mean([o['res'][k]['f1'] for o in v if o['lost'] == q]) for v in a[n]])
            )
            for n in TWO
            for k in MS
        ],
    )
head('Table S-XIX: short histories, one receiver, F1 score (%), neural prior, Ising prior, GNN, BP in LA and Bavaria')
R = {n: one('history', n) for n in TWO}
KS = ('Ours', 'PairBP', 'GNN', 'BP')
[row(q, [R[n][f'{k}_{q}']['f1'] for n in TWO for k in KS]) for q in (0.03, 0.1, 0.3)]
row('complete', [I[f'clear_{n}']['f1'][k] for n in TWO for k in KS])
head(f'Table S-XX: short histories, neighborhood groups, F1 score (%), {MS} in LA and Bavaria')
[row(q, [ex(f'history_{n}_{q}', k) for n in TWO for k in MS]) for q in (0.03, 0.1, 0.3)]
head('Table S-XXI: states of one interval earlier, F1 score (%)')
R = {n: one('earlier', n) for n in STATIONS}
row('earlier states only', [R[n]['last'] for n in STATIONS])
row('counts only', [base(n, 'Ours', 0) for n in STATIONS])
row('both', [R[n]['Ours']['f1'] for n in STATIONS])
row('new alarms detected (%)', [100 * np.mean([E[f'{n}_{s}']['new_found'] for s in (0, 1)]) for n in STATIONS], 0)
head('Table S-XXII: removal of one part, one receiver, F1 score (%) and errors in LA and Bavaria')
R = {n: one('removal', n) for n in TWO}
row('complete', [one('clear', n)['Ours_0.25'][q] for n in TWO for q in ('f1', 'wrong')])
[row(v, [R[n][v][q] for n in TWO for q in ('f1', 'wrong')]) for v in R['LA']]
head(
    'Table S-XXIII: removal of one part, neighborhood groups, F1 score (%) and differences in two repetitions, LA and Bavaria'
)
row('complete', [np.mean([base(n, 'Ours', s) for s in (0, 1)]) for n in TWO])
for v in (
    'no learned prior',
    'one round',
    'equal share',
    'two rounds',
    'no combined events',
    'Gaussian approximation',
    'separate network for each round',
    'constant variance',
    'no group network',
    'no fully connected network',
    'unit message weights',
    'no pairwise matrix',
):
    d = {
        n: [J(f"{RUNS}/extra/ablate_{n}_{v.replace(' ', '-')}_{s}.json")['res']['f1'] * 100 for s in (0, 1)]
        for n in TWO
    }
    row(v, [x for n in TWO for x in (np.mean(d[n]), d[n][0] - base(n, 'Ours', 0), d[n][1] - base(n, 'Ours', 1))])
head('Table S-XXIV: errors after 0, 20, 40, 80 queries, neighborhood groups')
Q = {n: [np.load(f'{RUNS}/queries/queries_{n}_{s}.npz') for s in (0, 1)] for n in FIELDS}
A = {n: [J(f) for f in G(f'asked_{n}_*.json')] for n in STATIONS}
for k, nm in (('doubt', 'Ours'), ('random', 'random order'), ('lmmse', 'LMMSE'), ('bp', 'BP')):
    [
        row(f'{NAME.get(nm, nm)}, {t}', [np.concatenate([z[k] for z in Q[n]], 1)[t].mean() for n in FIELDS])
        for t in (0, 20, 40, 80)
    ]
for k in ('LDAMP', 'GNN', 'NEBP'):
    [
        row(f'{NAME[k]}, {t}', [np.mean([np.mean(v[k]['wrong'][t]) for v in A[n]]) for n in STATIONS])
        for t in (0, 20, 40, 80)
    ]
head('Table S-XXV: errors after 0, 20, 40, 80 queries, randomized groups, weak signal')
for fr in ('0.25', '0.1'):
    [
        row(
            f'{float(fr) * 100:g} groups per 100 devices, {t}',
            [np.mean([np.mean(J(f)[fr]['wrong'][t]) for f in G(f'weak_{n}_*.json') if fr in J(f)]) for n in FIELDS],
        )
        for t in (0, 20, 40, 80)
    ]
head('Table S-XXVI: F1 score (%) for the same number of slots, weak signal')
U = {n: one('queries_only', n) for n in FIELDS}


def at(y, first, N, s):
    """mean F1 score for s slots per 100 devices by linear interpolation; first: number of slots of the
    first value"""
    return 100 * np.interp(s, 100 * (first + np.arange(len(y))) / N, y)


def counted(n, fr, s):
    v = [J(f)[fr] for f in G(f'weak_{n}_*.json') if fr in J(f)]
    return at(np.mean([np.mean(d['f1'], 1) for d in v], 0), v[0]['M'], v[0]['N'], s)


for s in (10, 25, 40):
    if s != 10:
        row(f'{s}: 25 groups', [counted(n, '0.25', s) for n in FIELDS])
    row(f'{s}: 10 groups', [counted(n, '0.1', s) for n in FIELDS])
    [
        row(f'{s}: queries only, {r}', [at(np.mean(U[n][r]['f1'], 1), 0, U[n]['N'], s) for n in FIELDS])
        for r in ('doubt', 'random')
    ]
head('Table S-XXVII: mean time (ms) for several slot lengths')
[row(f'polling, {L} symbols', [T['polling'][str(L)][n][0] for n in FIELDS], 0) for L in (8, 16, 24, 32, 64, 128)]
[row(f'SWEEPER, {L} symbols', T['0.1']['mean ms'][f'S{L}'], 0) for L in (16, 32, 128)]
head('Table S-XXIX: classes of the share of devices in alarm')
row('snapshots', T['snapshots per class'], 0)
PR = ('S128', 'S32', 'queries', 'poll energy', 'poll sequence', 'coded 12', 'coded 4')
for key, t in (('0.1', 'F1 score of 90 %'), ('two', 'at most 2 % of the devices with a wrong state')):
    for q in ('slots per 100', 'ms per 100'):
        out(t, q)
        [row(p, T[key][q][p], 0) for p in PR]
head('Tables IV and S-XXX: mean time and 95th percentile (ms)')
for key in ('0.1', '1.0'):
    out('guard time', key, 'ms')
    [row(p, T[key]['mean ms'][p], 0) for p in PR]
out('95th percentile, guard time 0.1 ms')
[row(p, T['0.1']['p95 ms'][p], 0) for p in PR]
best = {n: min(T['polling'], key=lambda L: T['polling'][L][n][0]) for n in FIELDS}
[
    row(f'polling, fastest length, {s}', [T['polling'][best[n]][n][i] for n in FIELDS], 0)
    for i, s in ((0, 'mean'), (1, '95th percentile'))
]
out('share of devices in alarm (%) above which SWEEPER is faster than coded ALOHA', T['crossover'])
out('mean time (ms) with a common power control error of 3 dB', T['strong error'])
head('Table S-XXXI: coded ALOHA with and without the learned prior')
R = {n: one('aloha', n) for n in FIELDS}
[
    row(t, [np.mean(R[n][k]) for n in FIELDS])
    for k, t in (
        ('need', 'packets, without'),
        ('best', 'packets, with'),
        ('slots', 'slots, without'),
        ('slots_prior', 'slots, with'),
    )
]
head('Table S-XXXII: changes from one snapshot to the next')
[
    row(t, [E[f'changes_{n}'][k] for n in FIELDS], 0)
    for k, t in (
        ('median', 'changes, median'),
        ('p99', 'changes, 99th percentile'),
        ('most_new', 'new alarms, maximum'),
        ('ms_mean', 'time (ms), mean'),
        ('ms_p99', 'time (ms), 99th percentile'),
    )
]
head('Table S-XXXIII: adaptive splitting')
[
    row(t, [SP[n][k] for n in FIELDS], d)
    for k, t, d in (('slots', 'slots', 0), ('errors', 'errors', 1), ('errors_sweeper', 'errors, SWEEPER', 1))
]
S1, S2 = J(f'{ONE}/sequences.json'), J(f'{ONE}/sequences_prior.json')
head('Table S-XXXIV: device-specific sequences, F1 score (%) for offsets of 0, 0.1, 0.3, 1, 3, 10, 20 kHz')
for n in TWO:
    [
        row(
            f'{n}, {L} symbols, delay {d}',
            [100 * r['f1'] for r in S1[n] if r['T'] == L and r['delay'] == d and 'ortho' not in r],
        )
        for L in (448, 896, 1792)
        for d in (0, 8)
    ]
    row(f'{n}, orthogonal, 0, 0.1, 1 kHz', [100 * r['f1'] for r in S1[n] if 'ortho' in r and r['F'] in (0, 100, 1000)])
head('Table S-XXXV: sequences with the alarm rates and with the Ising prior, F1 score (%)')
[row(f"{n}, {r['T']} symbols, {r['F'] / 1000:g} kHz", [r['single'], r['prior']]) for n in TWO for r in S2[n]]
head('Values in the text')
K = lambda f: [f(E[f'{n}_{s}']) for n in STATIONS for s in (0, 1)]
out(
    'errors at devices with a different neighbor, share of these devices',
    np.round([np.mean(K(lambda v: v['errors_at_edge'])), np.mean(K(lambda v: v['devices_at_edge']))], 2),
)
out(
    'snapshots with fewer than four devices in alarm: false and missed alarms',
    [sum(K(lambda v: v['quiet'][q])) for q in ('false', 'missed')],
)
out(
    'devices corrected by 20 queries, without a query of their own, newly incorrect',
    {n: np.round(E[f'corrected_{n}'], 2).tolist() for n in STATIONS},
)
out(
    'second evaluation in East Germany (F1 score, errors)',
    {k: np.round(v, 1).tolist() for k, v in E['second_evaluation'].items()},
)
out('largest share of devices with the same groups', max(E[f'{n}_{s}']['shared'] for n in FIELDS for s in (0, 1)))
out(
    'parameters of the complete model (millions)',
    {
        n: round(
            sum(v.numel() for v in torch.load(f'{RUNS}/ours/{n}_25_0.pt', weights_only=False)['state'].values()) / 1e6,
            2,
        )
        for n in ('LA', 'EastGermany')
    },
)
out(
    'neighborhood groups, East Germany, unused snapshots (F1 score, %)',
    {k: round(np.mean([one('unused', 'EastGermany', s)[k]['f1'] for s in (3, 4, 5)]), 1) for k in ('Ours', 'GNN')},
)
R = [one('undisturbed', 'LA', s) for s in (0, 1)]
out(
    'trained without impairments, neighborhood groups, Los Angeles (F1 score, %)',
    {
        c: {k: round(np.mean([[r['f1'][k] for r in v if r['cond'] == c][0] for v in R]), 1) for k in ('Ours', 'LDAMP')}
        for c in ('nominal', 'interferer 20%')
    },
)
for n in FIELDS:
    F = field(n)
    te = setup(n, 0.25, 0)['te']
    k = F['X'][te].sum(1)
    b = F['te'] // dict(LA=96, Bay=96, Bavaria=112, EastGermany=112).get(n, 60)
    big = F['X'][F['te']].sum(1) >= 60
    same = []
    none = []
    for s in (0, 1, 2):
        A = groups(F['P'], int(0.25 * F['N']), np.random.default_rng(1000 + s))[0]
        c = [tuple(v) for v in A.T.astype(int)]
        same.append(np.mean([c.count(v) > 1 for v in c]))
        none.append(int((A.sum(0) == 0).sum()))
    out(
        n,
        'neighborhood groups: share of devices with the same groups as another one or without a group %.2f, devices without a group'
        % np.mean(same),
        none,
        '; blocks of the test period',
        len(np.unique(b)),
        'with 60 or more devices in alarm',
        len(np.unique(b[big])),
    )
from intervals import load

te, P, _ = load('Telecom474', 'clear')
F = field('Telecom474')
k = F['X'][te].sum(1)
top = F['X'][F['tr']].sum(1).max()
per = {d: 100 * np.mean([v for v in P[d].values()], 0) for d in ('Ours', 'PairBP', 'LMMSE', 'MLP', 'LDAMP')}
out(
    'Telecom 474, snapshots with more alarms than each past snapshot',
    int((k > top).sum()),
    {d: round(float(v[k > top].mean()), 1) for d, v in per.items()},
    'other snapshots with 60 or more',
    {d: round(float(v[(k >= 60) & (k <= top)].mean()), 1) for d, v in per.items()},
)
