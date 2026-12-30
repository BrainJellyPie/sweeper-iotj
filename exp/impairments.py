"""Measurements with impairments: Rician fading, missed replies, an interferer, power control errors and
noise.  Symbol by symbol for testing, with mean and variance for training."""

from base import *

CONDITIONS = {
    'nominal': {},
    'fading 15 dB': dict(K=15.0),
    'fading 10 dB': dict(K=10.0),
    'fading 5 dB': dict(K=5.0),
    'missed 2%': dict(miss=0.02),
    'missed 5%': dict(miss=0.05),
    'missed 10%': dict(miss=0.1),
    'interferer 10%': dict(Iq=0.1, Ip=1.0),
    'interferer 20%': dict(Iq=0.2, Ip=1.0),
    'power 2 dB': dict(s=2.0),
    'power 3 dB': dict(s=3.0),
    'snr 0 dB': dict(snr=0.0),
    'Rayleigh': dict(K=-30.0),
    'power 6 dB': dict(s=6.0),
}
ONE_RECEIVER = (
    'nominal',
    'fading 5 dB',
    'Rayleigh',
    'missed 10%',
    'interferer 20%',
    'power 3 dB',
    'power 6 dB',
    'snr 0 dB',
)  # Table S-XVI
NEIGHBORHOOD = tuple(CONDITIONS)[:12]  # Table S-XVII


def wave(x, A, r, L=512, snr=10.0, s=1.0, K=None, miss=0.0, Iq=0.0, Ip=0.0):
    """K: Rician factor in dB, miss: share of missed replies, Iq: share of slots with an interferer, Ip:
    its power relative to one device"""
    v0 = 10 ** (-snr / 10)
    a = np.log(10) / 10 * s
    out = np.zeros((len(x), len(A)))
    for b in range(len(x)):
        for m in range(len(A)):
            k = int(round(float(x[b] @ A[m])))
            k = r.binomial(k, 1 - miss) if miss and k else k
            n = (r.standard_normal(L) + 1j * r.standard_normal(L)) * np.sqrt(v0 / 2)
            z = n
            if k:
                p = np.exp(0.5 * a * r.standard_normal(k))
                if K is not None:
                    q = 10 ** (K / 10)
                    h = np.sqrt(q / (q + 1)) + np.sqrt(1 / (q + 1) / 2) * (
                        r.standard_normal(k) + 1j * r.standard_normal(k)
                    )
                    p = p * np.abs(h)
                z = z + (p[:, None] * np.exp(2j * np.pi * r.random((k, L)))).sum(0)
            if Iq and r.random() < Iq:
                z = z + np.sqrt(Ip) * np.exp(2j * np.pi * r.random(L))
            out[b, m] = (np.abs(z) ** 2).mean() - v0
    return (out / np.exp(0.5 * a * a)).astype('f4')


def mixed(A, L=512):
    """training measurements whose impairments are drawn anew for each snapshot"""
    ix, ok, _ = edges(A)
    ix, ok = ix.numpy(), ok.numpy()

    def meas(x, B, r):
        n = len(x)
        u = lambda lo, hi: r.uniform(lo, hi, (n, 1, 1))
        X = x[:, ix] * ok
        X = X * (r.random(X.shape) >= u(0, 0.1))
        a = np.log(10) / 10 * u(0, 3)
        Kf = 10 ** (u(3, 25) / 10)
        h2 = (np.sqrt(Kf / (Kf + 1)) + np.sqrt(1 / (Kf + 1) / 2) * r.standard_normal(X.shape)) ** 2 + (
            np.sqrt(1 / (Kf + 1) / 2) * r.standard_normal(X.shape)
        ) ** 2
        p = X * np.exp(a * r.standard_normal(X.shape)) * h2 / np.exp(a * a / 2)
        I = (r.random((n, X.shape[1])) < u(0, 0.2)[..., 0]) * u(0, 2)[..., 0]
        v0 = 10 ** (-u(0, 15)[..., 0] / 10)
        S = p.sum(-1) + I
        S2 = (p**2).sum(-1) + I**2
        return (S + np.sqrt(np.maximum(S**2 - S2 + 2 * v0 * S + v0**2, 0) / L) * r.standard_normal(S.shape)).astype(
            'f4'
        )

    return meas


def adapt(S, sd):
    """replaces the training and validation measurements of a condition by impaired ones; returns also a
    function for further snapshots"""
    meas = mixed(S['A'])
    q = np.random.default_rng(7 + sd)
    many = lambda X, b=50: np.concatenate([meas(X[i : i + b], None, q) for i in range(0, len(X), b)])
    return {**S, 'meas': meas, 'yv': many(S['Xv'])}, many


def evaluate(S, M, sd, conditions):
    """F1 score of the decoders in M under each condition, with the threshold of the impaired validation
    measurements"""
    R = []
    th = {k: tune(predict(m, S['yv']), S['Xv']) for k, m in M.items()}
    for c in conditions:
        y = wave(S['Xt'], S['A'], np.random.default_rng(900 + sd), **CONDITIONS[c])
        f = {k: float(100 * f1s(predict(m, y), S['Xt'], th[k]).mean()) for k, m in M.items()}
        R.append(dict(cond=c, f1=f))
        print(S['name'], sd, c, {k: round(v, 1) for k, v in f.items()}, flush=True)
    return R


# ---- power control error of a device that is the same in all of its slots of a collection
def meas_common(A, R):
    ix, ok, _ = edges(A)
    ix, ok = ix.numpy(), ok.numpy()
    v0 = 10 ** (-R['snr'] / 10)
    L = R['L']
    a = np.log(10) / 10 * R['err']

    def meas(x, B, r):
        p = x * np.exp(a * r.standard_normal(x.shape)) / np.exp(a * a / 2)
        q = p[:, ix] * ok
        S = q.sum(-1)
        S2 = (q**2).sum(-1)
        return (S + np.sqrt(np.maximum(S**2 - S2 + 2 * v0 * S + v0**2, 0) / L) * r.standard_normal(S.shape)).astype(
            'f4'
        )

    return meas


def wave_common(x, A, r, R, bias=0.0):
    """symbol by symbol, one power for each device and snapshot; bias: error of the assumed noise level in
    dB"""
    v0 = 10 ** (-R['snr'] / 10)
    a = np.log(10) / 10 * R['err']
    L = R['L']
    out = np.zeros((len(x), len(A)))
    g = [np.where(q > 0)[0] for q in A]
    for b in range(len(x)):
        p = x[b] * np.exp(0.5 * a * r.standard_normal(x.shape[1]))
        for m in range(len(A)):
            j = g[m][x[b][g[m]] > 0]
            z = (r.standard_normal(L) + 1j * r.standard_normal(L)) * np.sqrt(v0 / 2)
            if len(j):
                z = z + (p[j][:, None] * np.exp(2j * np.pi * r.random((len(j), L)))).sum(0)
            out[b, m] = (np.abs(z) ** 2).mean() - v0 * 10 ** (bias / 10)
    return (out / np.exp(0.5 * a * a)).astype('f4')
