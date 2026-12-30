"""Device-specific sequences whose correlation is converted into a likelihood ratio and combined with the
alarm rates or with the Ising prior (Table S-XXXV); weight and threshold from validation snapshots; writes
runs/one/sequences_prior.json.  Needs the results of the task ising_clear"""

from scipy.special import ive

from base import *
from ising import infer, selected

FS = 125e3
g0 = np.log(10) / 10
OUT = {}


def trial(X, T, F, Dl, r):
    B, N = X.shape
    C = np.exp(2j * np.pi * r.random((N, T)))
    nf = 2 * int(2 ** np.ceil(np.log2(T)))
    fr = np.fft.fftfreq(nf, 1 / FS)
    ok = np.abs(fr) <= max(F, 1e-6)
    out = np.zeros((B, N))
    pw = np.zeros(B)
    t = np.arange(T + Dl)
    for b in range(B):
        on = np.where(X[b] > 0)[0]
        y = (r.standard_normal(T + Dl) + 1j * r.standard_normal(T + Dl)) / np.sqrt(2)
        for i in on:
            d = r.integers(0, Dl + 1)
            y[d : d + T] += (
                np.exp(0.5 * g0 * r.standard_normal())
                * np.exp(1j * (2 * np.pi * r.random() + 2 * np.pi * r.uniform(-F, F) * t[d : d + T] / FS))
                * C[i]
            )
        s = 0
        for d in range(Dl + 1):
            s = np.maximum(s, (np.abs(np.fft.fft(y[None, d : d + T] * C.conj(), nf, axis=1)[:, ok]) ** 2).max(1) / T)
        out[b] = s
        pw[b] = (np.abs(y) ** 2).mean()
    nc = max(1.0, (Dl + 1) * max(1.0, 2 * F * T / FS))
    P = np.maximum(pw - 1, 1.0)[:, None]
    u = 2 * np.sqrt(out * T) / P
    return np.clip(-T / P + np.log(ive(0, u)) + u - np.log(nc), -30, 30)


for n in ('LA', 'Bavaria'):
    Fd, Ps = field(n), selected(n)
    pick = lambda ix, m: Fd['X'][ix[np.linspace(0, len(ix) - 1, m).astype(int)]].astype(int)
    Xv, Xt = pick(Fd['va'], 80), pick(Fd['te'], 60)
    rows = []
    pi = np.clip(Fd['X'][Fd['tr']].mean(0), 0.002, 0.998)
    lo = np.log(pi / (1 - pi))
    for T in (448, 1792):
        for F in (0, 1000, 20000):
            r = np.random.default_rng(1)
            lt = trial(Xt, T, F, 8, r)
            lv = trial(Xv, T, F, 8, r)
            o = {}
            for nm in ('single', 'prior'):
                best = None
                for w in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
                    zv = w * lv + lo if nm == 'single' else infer(Ps, w * lv)
                    th = tune(zv, Xv)
                    v = float(f1s(zv, Xv, th).mean())
                    if best is None or v > best[0]:
                        best = (v, w, th)
                zt = best[1] * lt + lo if nm == 'single' else infer(Ps, best[1] * lt)
                o[nm] = 100 * float(f1s(zt, Xt, best[2]).mean())
                o['w_' + nm] = best[1]
            rows.append(dict(T=T, F=F, **o))
            print(n, T, F, {k: round(v, 2) for k, v in o.items()}, flush=True)
    OUT[n] = rows
json.dump(OUT, open(f'{ONE}/sequences_prior.json', 'w'))
