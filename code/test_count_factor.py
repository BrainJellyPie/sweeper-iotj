"""Compares count_factor.c with the enumeration of all 2^d states and with finite differences."""

import itertools, time, numpy as np, torch
from decoders import CountFactor, _C

r = np.random.default_rng(0)
D = 11
n = 21
d = r.integers(4, D + 1, n)
p = (r.random((n, D)) * 0.96 + 0.02).astype('f4')
g = (r.random((n, D + 1)) + 0.01).astype('f4')
for k in range(n):
    p[k, d[k] :] = 0
m = np.empty_like(p)
_C.count_msg(p, g, n, D, m)


def f(P, G, d, j):
    u = [0.0, 0.0]
    for s in itertools.product((0, 1), repeat=d):
        u[s[j]] += np.prod([P[i] if s[i] else 1 - P[i] for i in range(d) if i != j]) * G[sum(s)]
    return np.log(u[1] / u[0])


print(
    'largest message error against enumeration  %.1e'
    % max(abs(f(p[k].astype(float), g[k].astype(float), d[k], j) - m[k, j]) for k in range(n) for j in range(d[k]))
)
w = r.standard_normal(p.shape).astype('f4')
for k in range(n):
    w[k, d[k] :] = 0
a, b = np.empty_like(p), np.empty_like(g)
_C.count_vjp(p, g, n, D, w, a, b)
e = 0
for k in range(0, n, 4):
    P, G = p[k].astype(float), g[k].astype(float)
    L = lambda P, G: sum(f(P, G, d[k], j) * w[k, j] for j in range(d[k]))
    h = 1e-5
    for i in range(d[k]):
        u, v = P.copy(), P.copy()
        u[i] += h
        v[i] -= h
        e = max(e, abs((L(u, G) - L(v, G)) / 2 / h - a[k, i]))
    for i in range(d[k] + 1):
        u, v = G.copy(), G.copy()
        u[i] += h
        v[i] -= h
        e = max(e, abs((L(P, u) - L(P, v)) / 2 / h - b[k, i]))
print('largest gradient error against differences %.1e' % e)
n, D = 8320, 20
p = r.random((n, D)).astype('f4')
g = r.random((n, D + 1)).astype('f4')
m = np.empty_like(p)
a = np.empty_like(p)
b = np.empty_like(g)
t = time.time()
[_C.count_msg(p, g, n, D, m) for _ in range(50)]
t1 = time.time()
[_C.count_vjp(p, g, n, D, p, a, b) for _ in range(50)]
print('%d groups of %d: messages %.2f ms, gradients %.2f ms' % (n, D, (t1 - t) * 20, (time.time() - t1) * 20))
