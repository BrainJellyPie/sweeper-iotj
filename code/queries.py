"""Individual queries after the counting phase: one slot for one device, whose reply enters the inference as a
group with a single member."""

from common import *


def measure(k, r, radio):
    """energy measurement of a slot in which k devices transmit; k is an integer array"""
    v0, a, L, out = 10 ** (-radio['snr'] / 10), np.log(10) / 10 * radio['err'], radio['L'], np.zeros(k.shape)
    f = out.ravel()
    for i, c in enumerate(k.ravel()):
        n = (r.standard_normal(L) + 1j * r.standard_normal(L)) * np.sqrt(v0 / 2)
        z = (
            n
            if c == 0
            else (np.exp(0.5 * a * r.standard_normal(c))[:, None] * np.exp(2j * np.pi * r.random((c, L)))).sum(0) + n
        )
        f[i] = (np.abs(z) ** 2).mean() - v0
    return out / np.exp(0.5 * a * a)


def choose(p, asked, rule, r):
    """next device of each snapshot.  rule 'doubt': the one whose probability of an alarm is closest to
    one half, at most three times; rule 'random': random order"""
    u = np.minimum(p, 1 - p) if rule == 'doubt' else r.random(p.shape)
    u = np.where(asked >= (3 if rule == 'doubt' else 1), -1.0, u)
    j = u.argmax(1)
    return j, u[np.arange(len(p)), j] > 0


def run_queries(m, y, X, S, T=60, rule='doubt', seed=0, keep=(), **kw):
    """T queries for each snapshot; returns the errors, the F1 scores and the probabilities after 0..T
    queries and the queried devices"""
    r = np.random.default_rng(seed)
    B, N = X.shape
    b = np.arange(B)
    jx, jo, jy = np.zeros((B, 0, 1), int), np.zeros((B, 0, 1), 'f4'), np.zeros((B, 0), 'f4')
    asked = np.zeros((B, N), int)
    W, K, Fs = [], {}, []
    for t in range(T + 1):
        z = (
            predict(m, y, 500, ask=None, **kw)
            if t == 0
            else np.concatenate(
                [
                    m(
                        torch.tensor(y[i : i + 500]),
                        ask=(
                            torch.tensor(jx[i : i + 500]),
                            torch.tensor(jo[i : i + 500]),
                            torch.tensor(jy[i : i + 500]),
                        ),
                        **kw
                    )
                    .detach()
                    .numpy()
                    for i in range(0, B, 500)
                ]
            )
        )
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        W.append(((p > 0.5) != X).sum(1))
        Fs.append(f1s(p, X, 0.5))
        if t in keep:
            K[t] = p.astype('f4')
        if t == T:
            break
        j, ok = choose(p, asked, rule, r)
        j = np.where(ok, j, 0)
        asked[b[ok], j[ok]] += 1
        x = (X[b, j] * ok).astype(int)
        jx, jo, jy = (
            np.concatenate([jx, j[:, None, None]], 1),
            np.concatenate([jo, ok[:, None, None].astype('f4')], 1),
            np.concatenate([jy, measure(x, r, S['radio'])[:, None].astype('f4')], 1),
        )
    return dict(wrong=np.array(W), f1=np.array(Fs), keep=K, asked=(jx, jo, jy))


def first_exact(W):
    e = W == 0
    return np.where(e.any(0), e.argmax(0), len(W))
