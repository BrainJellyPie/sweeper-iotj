"""Device-specific sequences and a receiver that searches the delay and the frequency of each device (Table
S-XXXIV, Fig. 6(c) and (d)); writes runs/one/sequences.json"""

import json

import numpy as np
from scipy.linalg import hadamard

from paths import ONE
from fields import field

FS = 125e3
a = np.log(10) / 10
OUT = {}


def f1(h, X):
    tp = (h & (X > 0)).sum(1)
    return 2 * tp / (h.sum(1) + X.sum(1) + 1e-9)


def trial(X, T, F, Dl, r, ortho):
    """statistic of each device for each snapshot; F largest offset in Hz, Dl largest delay in symbols, 0
    dB per symbol"""
    B, N = X.shape
    C = (
        np.exp(2j * np.pi * r.random((N, T)))
        if not ortho
        else (hadamard(T)[:N] * np.exp(2j * np.pi * r.random(T))[None])
    )
    nf = 2 * int(2 ** np.ceil(np.log2(T)))
    fr = np.fft.fftfreq(nf, 1 / FS)
    ok = np.abs(fr) <= max(F, 1e-6)
    out = np.zeros((B, N))
    t = np.arange(T + Dl)
    for b in range(B):
        on = np.where(X[b] > 0)[0]
        y = (r.standard_normal(T + Dl) + 1j * r.standard_normal(T + Dl)) / np.sqrt(2)
        for i in on:
            d = r.integers(0, Dl + 1)
            y[d : d + T] += (
                np.exp(0.5 * a * r.standard_normal())
                * np.exp(1j * (2 * np.pi * r.random() + 2 * np.pi * r.uniform(-F, F) * t[d : d + T] / FS))
                * C[i]
            )
        s = 0
        for d in range(Dl + 1):
            s = np.maximum(s, (np.abs(np.fft.fft(y[None, d : d + T] * C.conj(), nf, axis=1)[:, ok]) ** 2).max(1) / T)
        out[b] = s
    return out


def best(s, X):
    g = np.quantile(s, np.linspace(0.2, 0.9999, 400))
    v = [f1(s > q, X).mean() for q in g]
    j = int(np.argmax(v))
    return float(v[j]), float(((s > g[j]) != X).sum(1).mean())


for n in ('LA', 'Bavaria'):
    Fd = field(n)
    te = Fd['te'][np.linspace(0, len(Fd['te']) - 1, 60).astype(int)]
    X = Fd['X'][te]
    N = X.shape[1]
    big = X.sum(1) >= 0.125 * N
    rows = []
    for T, l in (
        (448, 'same energy'),
        (896, 'twice the energy'),
        (1792, 'four times the energy'),
    ):  # mean transmitted energy of a device in SWEEPER: 3.5 slots of 128 symbols
        for F in (0, 100, 300, 1000, 3000, 10000, 20000):
            for Dl in (0, 8):
                r = np.random.default_rng(1)
                s = trial(X, T, F, Dl, r, False)
                v = best(s, X)
                vb = best(s[big], X[big]) if big.sum() > 3 else (np.nan, np.nan)
                rows.append(dict(T=T, F=F, delay=Dl, f1=v[0], err=v[1], f1_big=vb[0], err_big=vb[1]))
                print(
                    n,
                    l,
                    'offset',
                    F,
                    'Hz, delay',
                    Dl,
                    'F1 %.3f err %.1f | large events F1 %.3f err %.1f' % (*v, *vb),
                    flush=True,
                )
    To = 256 if N <= 256 else 512
    for F in (0, 20, 50, 100, 200, 500, 1000):
        r = np.random.default_rng(1)
        s = trial(X, To, F, 0, r, True)
        v = best(s, X)
        vb = best(s[big], X[big])
        rows.append(dict(T=To, F=F, delay=0, ortho=True, f1=v[0], err=v[1], f1_big=vb[0], err_big=vb[1]))
        print(n, 'orthogonal', To, 'offset', F, 'F1 %.3f err %.1f | large %.3f %.1f' % (*v, *vb), flush=True)
    OUT[n] = rows
json.dump(OUT, open(f'{ONE}/sequences.json', 'w'))
