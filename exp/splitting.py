"""Adaptive splitting with the same radio as SWEEPER, and the time that a device in alarm transmits (Table
S-XXXIII, Section S-X); writes runs/one/splitting.json.  Needs the results of the task weak"""

from base import *
import protocol as pr
from queries import measure

SY = 8e-3
rng = np.random.default_rng(3)
OUT = {}


def aloha(k, r, need):
    """slotted ALOHA: slots and transmitted packets"""
    t = tx = 0
    n = k
    while n > k - need:
        t += 1
        s = r.binomial(n, 1 / n)
        tx += s
        n -= s == 1
    return t, tx


def irsa(k, r, need, load=0.75):
    """coded ALOHA as in protocol.py: slots and transmitted packets"""
    t = got = tx = 0
    wait = k
    while got < need:
        n = max(int(np.ceil(wait / load)), 3)
        d = np.minimum(r.choice([2, 3, 8], wait, p=[0.5, 0.28, 0.22]), n)
        s = [r.choice(n, q, replace=False) for q in d]
        left = set(range(wait))
        at = [[] for _ in range(n)]
        occ = [set() for _ in range(n)]
        for i in left:
            for j in s[i]:
                at[j].append(i)
        for m in range(n):
            t += 1
            tx += len(at[m])
            occ[m] = {i for i in at[m] if i in left}
            go = [m]
            while go:
                o = occ[go.pop()]
                if len(o) == 1:
                    i = next(iter(o))
                    left.discard(i)
                    got += 1
                    for j in s[i]:
                        if j <= m:
                            occ[j].discard(i)
                            go.append(j)
            if got >= need:
                return t, tx
        wait = len(left)
    return t, tx


for n in FIELDS:
    d = J(f'{ONE}/weak_{n}_0.json')
    v = d['0.25']
    k = np.array(v['k']).astype(int)
    N, M = v['N'], v['M']
    ok = np.array(v['f1']) >= 0.9 - 1e-9
    q = np.where(ok.any(0), ok.argmax(0), len(ok) - 1)
    S, _ = one_receiver(n, 0, radio=LOW)
    X = S['Xt'][study(S['te'])]
    own = ((X @ S['A'].sum(0)) / k + np.minimum(q, k) / k) * 128 * SY
    a, c = [], []  # queries: upper bound, each one answered by a device in alarm
    for kk in k:
        need = int(np.ceil(0.9 / 1.1 * kk))
        rng.permutation(N)  # not used, like the tree below: keeps the random numbers of the article
        a.append(aloha(kk, rng, need)[1] / kk * 224 * SY)
        c.append(irsa(kk, rng, need)[1] / kk * 224 * SY)
        pr.tree(kk, rng, need)
    o = pr.order(S['P'])
    WU = np.array([pr.bisect_radio(x[o], lambda c: float(measure(np.array([int(c)]), rng, LOW)[0])) for x in X])
    w = np.array(d['0.1']['wrong']).mean(1)
    b = max(int(round(WU[:, 1].mean() - d['0.1']['M'])), 0)
    OUT[n] = dict(
        slots=float(WU[:, 1].mean()),
        errors=float(WU[:, 0].mean()),
        errors_sweeper=float(w[b]),
        airtime=dict(sweeper=float(own.mean()), slotted=float(np.mean(a)), coded=float(np.mean(c))),
    )
    print(n, OUT[n], flush=True)
print(
    'mean transmission time of a device in alarm (ms)',
    {p: round(float(np.mean([OUT[n]['airtime'][p] for n in FIELDS])), 1) for p in ('sweeper', 'slotted', 'coded')},
)
json.dump(OUT, open(f'{ONE}/splitting.json', 'w'))
