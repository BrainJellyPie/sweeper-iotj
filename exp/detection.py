"""Error rate of the detection of one device in a polling slot (Table S-XXVIII) and the length of a slot with
a known sequence (Section S-X)"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2

A = np.log(10) / 10  # power control error of 1 dB


def energy(L, snr, r, B=40000):
    """energy receiver: larger one of the rates of false and missed detections (%) for the best threshold,
    by simulation"""
    v0 = 10 ** (-snr / 10)
    e0 = v0 * r.gamma(L, 1 / L, B)
    p = np.exp(A * r.standard_normal(B))
    e1 = r.noncentral_chisquare(2 * L, 2 * L * p / v0) * v0 / (2 * L)
    return 100 * min(max((e0 > t).mean(), (e1 < t).mean()) for t in np.linspace(v0, v0 + 1.2, 400))


def sequence(L, candidates, snr=1.0):
    """receiver that correlates with a known sequence and searches a number of combinations of delay and
    frequency"""
    x, w = np.polynomial.hermite_e.hermegauss(21)
    w = w / w.sum()
    P = np.exp(A * x)
    false = lambda t: 1 - (1 - np.exp(-t)) ** candidates
    missed = lambda t: sum(wi * ncx2.cdf(2 * t, 2, 2 * L * snr * p) for wi, p in zip(w, P))
    return false(brentq(lambda t: false(t) - missed(t), 1e-3, 200))


r = np.random.default_rng(0)
for snr in (10, 0, -5, -7.5):
    print('SNR', snr, 'dB:', {L: round(energy(L, snr, r), 2) for L in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)})
print(
    'symbols with a known sequence for an error rate below 0.1 %:',
    {c: next(L for L in range(8, 200) if sequence(L, c) < 1e-3) for c in (1, 16, 64, 256)},
)
