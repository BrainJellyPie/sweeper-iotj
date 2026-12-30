"""Randomized groups and helper functions that the scripts of this folder share."""

import glob
import json
import os

from paths import ONE, ROOT, RUNS
from common import *

LOW = dict(L=128, snr=0.0, err=1.0)  # weak signal: 128 symbols per slot, 0 dB
STATIONS = FIELDS[:4]  # road and river networks
J = lambda f: json.load(open(f))
G = lambda p: sorted(glob.glob(f'{ONE}/{p}'))


def rgroups(N, M, r, lo=8, hi=20):
    """randomized groups: random group sizes, devices assigned in random order; a duplicate at a
    transition moves to the end of the new order"""
    A = np.zeros((M, N), 'f4')
    sz = r.integers(lo, hi + 1, M)
    pool = []
    for m in range(M):
        g = set()
        while len(g) < sz[m]:
            if not pool:
                pool = list(r.permutation(N))
            j = pool.pop()
            if j in g:
                pool.insert(0, j) if len(pool) > 25 else None
                continue
            g.add(j)
        A[m, list(g)] = 1
    return A


def one_receiver(n, sd=0, fr=0.25, radio=RADIO):
    """condition with randomized groups and the measurements of the test snapshots"""
    N = field(n)['N']
    A = rgroups(N, int(fr * N), np.random.default_rng(3000 + sd))
    S = setup(n, fr, sd, radio, A=A)
    return S, S['wave'](S['Xt'], np.random.default_rng(500 + sd))


def cells(P, size=60):
    """divides the devices into cells of at most `size` neighbors by halving along the longer side"""
    out, todo = [], [np.arange(len(P))]
    while todo:
        ix = todo.pop()
        if len(ix) <= size:
            out.append(ix)
            continue
        ax = np.ptp(P[ix], 0).argmax()
        o = ix[np.argsort(P[ix, ax], kind='stable')]
        todo += [o[: len(o) // 2], o[len(o) // 2 :]]
    return out


def cell_groups(P, fr, r, size=60):
    """randomized groups inside each cell"""
    A = []
    for ix in cells(P, size):
        B = rgroups(len(ix), max(2, int(round(fr * len(ix)))), r, 8, min(20, len(ix)))
        Z = np.zeros((len(B), len(P)), 'f4')
        Z[:, ix] = B
        A.append(Z)
    return np.concatenate(A)


def put(S, zv, zt):
    """threshold from the validation snapshots, scores of the test snapshots; per: F1 score of each test
    snapshot"""
    th = tune(zv, S['Xv'])
    s = score(zt, S['Xt'], th)
    return dict(
        f1=100 * s[0],
        ap=s[1],
        wrong=s[2],
        solved=s[3],
        th=th,
        val=100 * float(f1s(zv, S['Xv'], th).mean()),
        per=[round(float(v), 4) for v in f1s(zt, S['Xt'], th)],
    )


def fitted(S, k, f=1.0, **kw):
    """trains one decoder with its selected settings; f scales the learning rate of a baseline"""
    return train(S, Sweeper, **kw) if k == 'Ours' else train(S, NETS[k], lr=LR[k] * f, P_=S['P'], combine=0.5, **kw)


def scored(S, m, yt):
    return put(S, predict(m, S['yv']), predict(m, yt))


def stored(kind, n, sd, fr=0.25, radio=RADIO):
    """a stored model of SWEEPER with randomized groups; kind clear or weak"""
    q = torch.load(f'{ONE}/{kind}_{n}_{fr}_{sd}.pt', weights_only=False)
    S = setup(n, fr, sd, radio, A=q['A'])
    m = Sweeper(S['A'], S['pi'], radio=S['radio'], **FINAL)
    m.load_state_dict(q['state'])
    return S, m.eval()


def keep(m, S, kind, n, sd, fr=0.25):
    torch.save(dict(state=m.state_dict(), A=S['A'], pi=S['pi']), f'{ONE}/{kind}_{n}_{fr}_{sd}.pt')


def study(te, B=150):
    return np.linspace(0, len(te) - 1, B).astype(
        int
    )  # snapshots of the studies of slots and time, evenly distributed in the test period


def fit_variance(y, c, least, floor):
    """coefficients r0, r1, r2 of the variance of a count, from measurements y with the true counts c"""
    from scipy.optimize import nnls

    e = (y - c) ** 2
    k = np.arange(16)
    w = np.array([(np.abs(c - a) < 0.5).sum() for a in k])
    g = w > least
    v = np.array([e[np.abs(c - a) < 0.5].mean() if b else np.nan for a, b in zip(k, g)])
    Q = np.stack([np.ones(g.sum()), k[g], k[g] ** 2], 1)
    s = np.sqrt(w[g]) / v[g]
    return np.maximum(nnls(Q * s[:, None], v[g] * s)[0], floor)
