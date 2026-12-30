"""SWEEPER and the decoders it is compared with.  Each decoder maps the measurements y [B,M] to the log-odds
[B,N] of an alarm."""

import os, ctypes, subprocess, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_so = f'{HERE}/count_factor.so'
if not os.path.exists(_so):
    subprocess.check_call(
        ['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', f'{HERE}/count_factor.c', '-o', _so, '-lm']
    )
_C = ctypes.CDLL(_so)
_f = np.ctypeslib.ndpointer('f4', flags='C')
_n = ctypes.c_int
_C.count_msg.argtypes = [_f, _f, _n, _n, _f]
_C.count_vjp.argtypes = [_f, _f, _n, _n, _f, _f, _f]


class CountFactor(torch.autograd.Function):
    """messages of a group whose number of devices in alarm is measured (count_factor.c)"""

    @staticmethod
    def forward(ctx, p, g):
        ctx.save_for_backward(p, g)
        B, M, D = p.shape
        r = np.empty((B, M, D), 'f4')
        _C.count_msg(np.ascontiguousarray(p.numpy()), np.ascontiguousarray(g.numpy()), B * M, D, r)
        return torch.from_numpy(r)

    @staticmethod
    def backward(ctx, w):
        p, g = ctx.saved_tensors
        B, M, D = p.shape
        a, b = np.empty((B, M, D), 'f4'), np.empty((B, M, D + 1), 'f4')
        _C.count_vjp(
            np.ascontiguousarray(p.numpy()),
            np.ascontiguousarray(g.numpy()),
            B * M,
            D,
            np.ascontiguousarray(w.numpy()),
            a,
            b,
        )
        return torch.from_numpy(a), torch.from_numpy(b)


def edges(A):
    """member table of each group: ix [M,D] device index (0 where unused), ok mask, sizes"""
    d = A.sum(1).astype(int)
    D = int(d.max())
    ix = np.zeros((len(A), D), int)
    ok = np.zeros((len(A), D), 'f4')
    for m, a in enumerate(A):
        j = np.where(a > 0)[0]
        ix[m, : len(j)] = j
        ok[m, : len(j)] = 1
    return torch.tensor(ix), torch.tensor(ok), d.astype('i4')


class CountLikelihood(nn.Module):
    """likelihood of a measurement for each count c: Gaussian with the variance v(c) = r0 + r1 c + r2 c^2,
    which starts from the values of the radio model"""

    def __init__(s, L=512, snr=10.0, err=1.0, flat=False):
        super().__init__()
        s.flat = flat
        v0 = 10 ** (-snr / 10)
        a = np.log(10) / 10 * err
        s.r = nn.Parameter(
            torch.log(
                torch.tensor([v0**2 / L + 2.5e-3, np.exp(a * a) - 1 + 2 * v0 / L + 1e-4, 1.0 / L], dtype=torch.float32)
            )
        )

    def forward(s, y, D, on=None):
        c = torch.arange(D + 1.0)
        r = s.r.exp()
        v = r[0] + r[1] * c + r[2] * c * c if not s.flat else (r[0] + r[1] * 5 + r[2] * 25).expand(D + 1)
        l = -0.5 * (y[..., None] - c) ** 2 / v - 0.5 * torch.log(v)
        l = l - l.max(-1, keepdim=True).values
        g = torch.exp(l) + 1e-6
        return (
            g if on is None else torch.where(on[..., None] > 0, g, torch.ones_like(g))
        )  # without a measurement, all counts are equally likely


class Counter(nn.Module):
    """count inference: belief propagation between groups and devices"""

    def __init__(s, A, radio=None, gauss=False):
        super().__init__()
        s.set_groups(A)
        s.lik = CountLikelihood(**(radio or {}))
        s.damp = nn.Parameter(torch.tensor(0.8))
        s.gauss = gauss

    def message(s, p, g, y):
        if not s.gauss:
            return CountFactor.apply(p, g).clamp(-10, 10)
        r = s.lik.r.exp()
        mu = p.sum(-1, keepdim=True)
        v = (p * (1 - p)).sum(-1, keepdim=True)
        a, b = (
            mu - p,
            v - p * (1 - p) + r[0] + r[1] * mu + r[2] * mu**2,
        )  # variant: Gaussian approximation of the sum over the other members
        return ((2 * (y[..., None] - a) - 1) / (2 * b)).clamp(-10, 10)

    def set_groups(s, A):
        s.ix, s.ok, s.dm = edges(A)
        s.N = A.shape[1]
        s.D = s.ix.shape[1]

    def gather(s, m):
        return torch.zeros(len(m), s.N).index_add(1, s.ix.flatten(), (m * s.ok).flatten(1))

    def forward(s, y, a, it=2, m=None, on=None, ask=None, g=None, wt=None):
        """ask = (ix [B,Q,d], ok, measurement [B,Q]): queries after the counting phase, different for
        each snapshot; wt [M,d]: learned weights of the messages"""
        g = s.lik(y, s.D, on) if g is None else g
        w = torch.sigmoid(s.damp)
        m, q = (torch.zeros(*y.shape, s.D), None) if m is None else m
        if ask is not None:
            jx, jo, jy = ask
            gq = s.lik(jy, jx.shape[-1])
            q = torch.zeros(jx.shape) if q is None else q
            B, Q, d = jx.shape
            fl = (jx + s.N * torch.arange(B)[:, None, None]).flatten()
            back = lambda q: torch.zeros(B * s.N).index_add(0, fl, (q * jo).flatten()).view(B, s.N)
        for _ in range(it):
            v = m if wt is None else m * wt
            tot = a + s.gather(v) + (back(q) if ask is not None else 0)
            p = torch.sigmoid((tot[:, s.ix] - v).clamp(-10, 10)) * s.ok
            n = s.message(p, g, y)
            if ask is not None:
                pq = torch.sigmoid((tot.gather(1, jx.flatten(1)).view(B, Q, d) - q).clamp(-10, 10)) * jo
                q = w * CountFactor.apply(pq, gq).clamp(-10, 10) + (1 - w) * q
            m = w * n + (1 - w) * m
        return s.gather(m if wt is None else m * wt) + (back(q) if ask is not None else 0), (m, q)


class PriorNetwork(nn.Module):
    """first two terms of the neural prior: a pairwise matrix and a fully connected network, both with the
    evidence and the beliefs of all devices as input"""

    def __init__(s, N, h, pair=True, dense=True):
        super().__init__()
        s.dense = dense
        s.net = nn.Sequential(nn.Linear(2 * N, h), nn.SiLU(), nn.LayerNorm(h), nn.Linear(h, N))
        nn.init.normal_(s.net[-1].weight, 0, 0.01)
        nn.init.zeros_(s.net[-1].bias)
        s.J = nn.Parameter(torch.zeros(2 * N, N)) if pair else None

    def forward(s, *z):
        z = [torch.tanh(v / 4) for v in z]
        v = torch.cat(z, 1)
        r = 0
        if s.dense:
            r = s.net(v)
        if s.J is not None:
            r = r + v @ s.J
        return r


class GroupNetwork(nn.Module):
    """third term of the neural prior: vectors of the devices are collected in each group, compared with
    the measurement and returned to the devices"""

    def __init__(s, A, d=16):
        super().__init__()
        A = torch.tensor(A)
        s.A, s.w = A, A.sum(1)
        s.up, s.dn = A / s.w[:, None], (A / A.sum(0).clamp(min=1)).T
        s.u = nn.Parameter(torch.randn(A.shape[1], d) * 0.3)
        s.v = nn.Parameter(torch.randn(A.shape[0], d) * 0.3)
        s.f = nn.Linear(2 + d, d)
        s.g = nn.Sequential(nn.Linear(2 * d + 3, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        s.o = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
        nn.init.normal_(s.o[-1].weight, 0, 0.01)
        nn.init.zeros_(s.o[-1].bias)

    def forward(s, e, b, y, on=None):
        x = F.silu(
            s.f(torch.cat([torch.tanh(e / 4)[..., None], torch.tanh(b / 4)[..., None], s.u.expand(len(y), -1, -1)], -1))
        )
        r = y - torch.sigmoid(b) @ s.A.T
        h = s.g(torch.cat([s.up @ x, s.v.expand(len(y), -1, -1), torch.stack([y / 4, y / s.w, r / 2], -1)], -1))
        h = h if on is None else h * on[..., None]
        return s.o(torch.cat([x, s.dn @ h], -1))[..., 0]


class Sweeper(nn.Module):
    """SWEEPER with the neural prior: rounds of count inference and learned prior; the options remove or
    replace single parts"""

    def __init__(
        s,
        A,
        pi,
        h=128,
        rounds=6,
        it=1,
        radio=None,
        parts='count prior',
        tie=False,
        pair=True,
        dense=True,
        gauss=False,
        edge=0,
        relay=0,
    ):
        super().__init__()
        N = A.shape[1]
        s.c = Counter(A, radio, gauss)
        s.pi = nn.Parameter(torch.logit(torch.tensor(pi, dtype=torch.float32).clamp(0.002, 0.998)))
        s.R, s.it = rounds, it
        s.on = parts.split()
        s.g = (
            nn.ModuleList([PriorNetwork(N, h, pair, dense) for _ in range(1 if tie else rounds)])
            if 'prior' in s.on
            else None
        )
        s.gain = nn.Parameter(torch.ones(rounds, N if tie else 1), requires_grad=tie)
        s.A = torch.tensor(A)
        s.relay = nn.ModuleList([GroupNetwork(A, relay) for _ in range(1 if tie else rounds)]) if relay else None
        s.wt = nn.Parameter(torch.ones(1 if edge == 1 else rounds + 1, *s.c.ix.shape)) if edge else None
        s.sh = nn.Parameter(torch.tensor([4.0, -1.2]))

    def set_groups(s, A):
        s.c.set_groups(A)
        s.A = torch.tensor(A)

    def evidence(s, y, a, m, on, ask, g=None, r=0):
        if 'count' in s.on:
            return s.c(y, a, s.it, m, on, ask, g, None if s.wt is None else s.wt[r % len(s.wt)])
        return (
            s.sh[0] * ((y / s.A.sum(1)) @ s.A / s.A.sum(0).clamp(min=1)) + s.sh[1],
            None,
        )  # variant: each measurement is divided equally among the members of the group

    def forward(s, y, known=None, on=None, allout=False, ask=None):
        k = 0 if known is None else known
        pi = a = s.pi.expand(len(y), -1)
        m = None
        o = []
        g = s.c.lik(y, s.c.D, on) if 'count' in s.on else None
        for r in range(s.R):
            e, m = s.evidence(y, a + k, m, on, ask, g, r)
            o.append(a + e + k)
            b = a + e + k
            a = pi + s.gain[r] * s.g[r % len(s.g)](e + k, b) if s.g is not None else pi
            if s.relay is not None:
                a = a + s.relay[r % len(s.relay)](e + k, b, y, on)
        e, m = s.evidence(y, a + k, m, on, ask, g, s.R)
        o.append(a + e + k)
        return o if allout else o[-1]


# ---------------------------------------------------------------- learned decoders used for comparison
class MLP(nn.Module):  # deep quantitative group testing (Grampurohit et al., 2025): counts -> MLP -> devices
    def __init__(s, A, pi, h=384):
        super().__init__()
        s.m = nn.Sequential(
            nn.Linear(A.shape[0], h),
            nn.SiLU(),
            nn.LayerNorm(h),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.LayerNorm(h),
            nn.Linear(h, A.shape[1]),
        )
        s.m[-1].bias.data = torch.logit(torch.tensor(pi, dtype=torch.float32).clamp(0.002, 0.998))

    def forward(s, y):
        return s.m(y / 4)


class LISTA(nn.Module):  # unrolled ISTA with learned weights (Gregor & LeCun)
    def __init__(s, A, pi, T=6):
        super().__init__()
        A = torch.tensor(A)
        L = float(torch.linalg.matrix_norm(A, 2)) ** 2
        s.W = nn.Parameter(A.T / L)
        s.S = nn.ParameterList([nn.Parameter(torch.eye(A.shape[1]) - A.T @ A / L) for _ in range(T)])
        s.t = nn.Parameter(torch.full((T, A.shape[1]), 0.01))
        s.o = nn.Parameter(torch.tensor([8.0, 0.0]))
        s.b = nn.Parameter(torch.full((A.shape[1],), -3.0))

    def forward(s, y):
        b = y @ s.W.T
        x = torch.zeros_like(b)
        for S, t in zip(s.S, s.t):
            x = F.relu(x @ S.T + b - t)
        return s.o[0] * x + s.o[1] + s.b


class LDAMP(nn.Module):  # unrolled approximate message passing with a learned denoiser per layer (Metzler et al.)
    def __init__(s, A, pi, T=4, h=128):
        super().__init__()
        N = A.shape[1]
        s.A = torch.tensor(A)
        s.B = nn.Parameter((torch.tensor(A) / torch.tensor(A).sum(0).clamp(min=1)).T)
        s.g = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * N, h), nn.SiLU(), nn.LayerNorm(h), nn.Linear(h, N)) for _ in range(T)]
        )
        s.pi = nn.Parameter(torch.logit(torch.tensor(pi, dtype=torch.float32).clamp(0.002, 0.998)))
        s.u = nn.Parameter(torch.ones(T))
        s.w = nn.Parameter(torch.full((T,), 2.0))

    def forward(s, y):
        z = s.pi.expand(len(y), -1)
        x = torch.sigmoid(z)
        for g, u, w in zip(s.g, s.u, s.w):
            r = x + u * (y - x @ s.A.T) @ s.B.T
            z = s.pi + w * r + g(torch.cat([r, x], 1))
            x = torch.sigmoid(z)
        return z


class GNN(nn.Module):  # bipartite graph neural network: message passing between groups and devices
    def __init__(s, A, pi, d=32, T=4):
        super().__init__()
        s.A = torch.tensor(A)
        s.e = nn.Parameter(torch.randn(A.shape[1], d) * 0.3)
        s.i = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        s.u = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
                for _ in range(2 * T)
            ]
        )
        s.o = nn.Linear(d, 1)
        s.T = T
        s.b = nn.Parameter(torch.logit(torch.tensor(pi, dtype=torch.float32).clamp(0.002, 0.998)))

    def forward(s, y):
        d = s.A.sum(1)
        x = s.e.expand(len(y), -1, -1)
        g = s.i(torch.stack([y / 4, y / d], -1))
        An = s.A / d[:, None]
        Ac = (s.A / s.A.sum(0).clamp(min=1)).T
        for k in range(s.T):
            g = g + s.u[2 * k](torch.cat([g, An @ x], 2))
            x = x + s.u[2 * k + 1](torch.cat([x, Ac @ g], 2))
        return s.o(x)[..., 0] + s.b


class Former(nn.Module):  # transformer over the groups, cross-attention for the devices
    def __init__(s, A, pi, d=48):
        super().__init__()
        s.i = nn.Linear(2, d)
        s.g = nn.Parameter(torch.randn(A.shape[0], d) * 0.3)
        s.q = nn.Parameter(torch.randn(A.shape[1], d) * 0.3)
        s.t = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True, norm_first=True), 2, enable_nested_tensor=False
        )
        s.a = nn.MultiheadAttention(d, 4, batch_first=True)
        s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 1))
        s.b = nn.Parameter(torch.logit(torch.tensor(pi, dtype=torch.float32).clamp(0.002, 0.998)))
        s.d = torch.tensor(A.sum(1))

    def forward(s, y):
        h = s.t(s.i(torch.stack([y / 4, y / s.d], -1)) + s.g)
        z = s.q.expand(len(y), -1, -1)
        return s.o(z + s.a(z, h, h, need_weights=False)[0])[..., 0] + s.b


class NeuralBP(nn.Module):  # sum-product with a trained weight on every edge and round (Nachmani et al.)
    def __init__(s, A, pi, T=6, radio=None):
        super().__init__()
        s.c = Counter(A, radio)
        s.pi = nn.Parameter(torch.logit(torch.tensor(pi, dtype=torch.float32).clamp(0.002, 0.998)))
        s.w = nn.Parameter(torch.ones(T + 1, *s.c.ix.shape))
        s.T = T

    def forward(s, y):
        a = s.pi.expand(len(y), -1)
        m = None
        c = s.c
        g = c.lik(y, c.D)
        m = torch.zeros(*y.shape, c.D)
        d = torch.sigmoid(c.damp)
        for t in range(s.T):
            q = m * s.w[t]
            p = torch.sigmoid(((a + c.gather(q))[:, c.ix] - q).clamp(-10, 10)) * c.ok
            m = d * CountFactor.apply(p, g).clamp(-10, 10) + (1 - d) * m
        return a + c.gather(m * s.w[-1])


class NEBP(
    nn.Module
):  # neural enhanced belief propagation (Satorras & Welling): a factor-graph GNN corrects the messages each round
    def __init__(s, A, pi, T=3, d=16, radio=None):
        super().__init__()
        s.c = Counter(A, radio)
        N = A.shape[1]
        s.pi = nn.Parameter(torch.logit(torch.tensor(pi, dtype=torch.float32).clamp(0.002, 0.998)))
        s.e = nn.Parameter(torch.randn(N, d) * 0.3)
        s.i = nn.Linear(2, d)
        s.T = T
        s.sz = torch.tensor(A.sum(1))
        s.dg = torch.tensor(A.sum(0)).clamp(min=1)[:, None]
        f = lambda i, o: nn.Sequential(nn.Linear(i, 2 * d), nn.SiLU(), nn.Linear(2 * d, o))
        s.ed = nn.ModuleList([f(2 * d + 2, d) for _ in range(T)])
        s.nv = nn.ModuleList([f(2 * d, d) for _ in range(T)])
        s.nf = nn.ModuleList([f(2 * d, d) for _ in range(T)])
        s.om = nn.ModuleList([nn.Linear(d, 2) for _ in range(T)])
        s.o = nn.Linear(d, 1)
        for q in s.om:
            nn.init.zeros_(q.weight)
            q.bias.data = torch.tensor([3.0, 0.0])
        nn.init.zeros_(s.o.weight)
        nn.init.zeros_(s.o.bias)

    def forward(s, y):
        c = s.c
        B = len(y)
        a = s.pi.expand(B, -1)
        g = c.lik(y, c.D)
        m = torch.zeros(*y.shape, c.D)
        w = torch.sigmoid(c.damp)
        hv = s.e.expand(B, -1, -1)
        hf = s.i(torch.stack([y / 4, y / s.sz], -1))
        for t in range(s.T):
            p = torch.sigmoid(((a + c.gather(m))[:, c.ix] - m).clamp(-10, 10)) * c.ok
            n = CountFactor.apply(p, g).clamp(-10, 10)
            n = w * n + (1 - w) * m
            q = (
                s.ed[t](
                    torch.cat([hv[:, c.ix], hf[:, :, None].expand(-1, -1, c.D, -1), n[..., None] / 4, p[..., None]], -1)
                )
                * c.ok[..., None]
            )
            hv = hv + s.nv[t](
                torch.cat(
                    [hv, torch.zeros(B, c.N, q.shape[-1]).index_add(1, c.ix.flatten(), q.flatten(1, 2)) / s.dg], -1
                )
            )
            hf = hf + s.nf[t](torch.cat([hf, q.sum(2) / s.sz[:, None]], -1))
            u = s.om[t](q)
            m = (n * torch.sigmoid(u[..., 0]) * 1.05 + u[..., 1]) * c.ok
        return a + c.gather(m) + s.o(hv)[..., 0]


# ---------------------------------------------------------------- decoders without gradient training
def lg(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p) - np.log1p(-p)


def noise_var(y, radio):
    v0 = 10 ** (-radio['snr'] / 10)
    a = np.log(10) / 10 * radio['err']
    c = np.maximum(y, 0)
    return v0**2 / radio['L'] + 2.5e-3 + (np.exp(a * a) - 1 + 2 * v0 / radio['L']) * c + c * c / radio['L']


def box_ls(A, y, lam, it=400):  # least squares inside the box [0,1] with an l1 penalty, accelerated projected gradient
    A, y = torch.tensor(A), torch.tensor(y)
    L = float(torch.linalg.matrix_norm(A, 2)) ** 2
    x = z = torch.full((len(y), A.shape[1]), 0.1)
    t = 1.0
    for _ in range(it):
        n = (z - ((z @ A.T - y) @ A + lam) / L).clamp(0, 1)
        u = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = n + (t - 1) / u * (n - x)
        x, t = n, u
    return x.numpy()


def lmmse(A, y, X, radio, sc):  # linear MMSE estimate with the covariance of the past snapshots
    mu = X.mean(0)
    S = np.cov(X.T) + 1e-4 * np.eye(X.shape[1])
    C = A @ S @ A.T
    R = np.diag(noise_var(y.mean(0), radio) * sc)
    return mu + (y - A @ mu) @ np.linalg.solve(C + R, A @ S)


def bp(
    A, y, pi, radio, it=30, damp=0.5, var=None
):  # belief propagation with independent devices; var replaces the coefficients of the variance
    c = Counter(A, radio)
    if var is not None:
        c.lik.r.data = torch.log(torch.tensor(var, dtype=torch.float32))
    c.damp.data = torch.logit(torch.tensor(damp))
    with torch.no_grad():
        a = torch.tensor(lg(np.clip(pi, 0.002, 0.998)), dtype=torch.float32).expand(len(y), -1)
        return (a + c(torch.tensor(y), a, it)[0]).numpy()


def gamp(A, y, pi, radio, it=40, damp=0.6):  # generalized AMP with a Bernoulli prior per device
    p0 = np.clip(pi, 0.002, 0.998)
    x = np.tile(p0, (len(y), 1))
    v = x * (1 - x)
    s = np.zeros_like(y)
    Vn = noise_var(y, radio)
    A2 = A**2
    l0 = lg(p0)
    for _ in range(it):
        tp = v @ A2.T + 1e-6
        p = x @ A.T - tp * s
        sn = (y - p) / (tp + Vn)
        s = damp * sn + (1 - damp) * s
        tr = 1 / np.maximum((1 / (tp + Vn)) @ A2, 1e-6)
        r = x + tr * (s @ A)
        z = np.clip(l0 + (r - 0.5) / tr, -12, 12)
        n = 1 / (1 + np.exp(-z))
        x = damp * n + (1 - damp) * x
        v = x * (1 - x)
    return z


def knn(y, yr, X, radio, k):  # mean of the past snapshots with the most similar measurements
    w = 1 / np.sqrt(noise_var(yr.mean(0), radio) + yr.var(0) * 0.05)
    a, b = y * w, yr * w
    d = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    j = np.argsort(d, 1)[:, :k]
    return lg(X[j].mean(1))


def logit_fit(Z, X, l2, mask=None, steps=400, lr=0.05):  # one l2-penalised logistic regression per output column
    Z, X = torch.tensor(Z, dtype=torch.float32), torch.tensor(X, dtype=torch.float32)
    mu, sd = Z.mean(0), Z.std(0) + 1e-3
    Q = (Z - mu) / sd
    W = torch.zeros(Q.shape[1], X.shape[1], requires_grad=True)
    b = torch.logit(X.mean(0).clamp(0.002, 0.998)).requires_grad_()
    o = torch.optim.Adam([W, b], lr)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    r = torch.Generator().manual_seed(0)
    for _ in range(steps):
        j = torch.randint(0, len(Q), (512,), generator=r)
        w = W if mask is None else W * mask
        l = F.binary_cross_entropy_with_logits(Q[j] @ w + b, X[j], reduction='none').sum(1).mean() + l2 * (w**2).sum()
        o.zero_grad()
        l.backward()
        o.step()
        sc.step()
    W = (W if mask is None else W * mask).detach() / sd[:, None]
    return W.numpy(), (b.detach() - (mu[:, None] * W).sum(0)).numpy()


# ---------------------------------------------------------------- training and scores
def fit(m, X, meas, seed, steps=1500, lr=3e-3, bs=64, wd=1e-3, drop=0.0, P_=None, combine=0.0):
    """binary cross-entropy after each step of count inference; moving average of the parameters; drop:
    largest share of receivers that are removed at random; combine: probability that a training snapshot
    combines two past ones"""
    r = np.random.default_rng(seed)
    o = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd, fused=os.environ.get('SWEEPER_FUSED', '1') == '1')
    sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps, pct_start=0.15)
    ours = isinstance(m, Sweeper)
    P = [p for p in m.parameters()]
    ema = [p.detach().clone() for p in P]
    for k in range(steps):
        x = X[r.integers(0, len(X), bs)]
        if combine:
            x = _combine(x, X[r.integers(0, len(X), bs)], P_, r, combine)
        y = torch.from_numpy(meas(x, m.A.numpy() if ours else None, r))
        kw = {}
        if ours:
            if drop:
                kw['on'] = torch.tensor((r.random(y.shape) >= r.random((len(y), 1)) * drop).astype('f4'))
        z = m(y, allout=True, **kw) if ours else [m(y)]
        x = torch.from_numpy(x)
        w = np.linspace(0.2, 1, len(z)) if len(z) > 1 else [1.0]
        l = sum(
            a * F.binary_cross_entropy_with_logits(q, x, reduction='none').sum(1).mean() for a, q in zip(w, z)
        ) / sum(w)
        o.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(P, 20.0)
        o.step()
        sc.step()
        d = 0.99 if k > 100 else 0.9
        with torch.no_grad():
            torch._foreach_lerp_(ema, P, 1 - d)
    with torch.no_grad():
        [p.copy_(e) for p, e in zip(P, ema)]
    return m.eval()


def _combine(x, x2, P, r, q):  # states on one side of a random line are replaced by those of another past snapshot
    th = r.random(len(x)) * 2 * np.pi
    d = np.cos(th)[:, None] * P[:, 0] + np.sin(th)[:, None] * P[:, 1]
    c = d[np.arange(len(x)), r.integers(0, len(P), len(x))]
    return np.where((d > c[:, None]) & (r.random(len(x)) < q)[:, None], x2, x)


def f1s(z, X, th=0.0):
    h = z > th
    tp = (h * X).sum(1)
    return 2 * tp / (h.sum(1) + X.sum(1) + 1e-9)


def tune(z, X):
    g = np.arange(-3, 2.01, 0.1)
    return float(g[int(np.argmax([f1s(z, X, q).mean() for q in g]))])


def score(z, X, th=0.0):
    from sklearn.metrics import average_precision_score

    h = z > th
    f = f1s(z, X, th)
    return (
        float(f.mean()),
        float(average_precision_score(X.ravel(), z.ravel())),
        float((h != X).sum(1).mean()),
        float((h == X).all(1).mean()),
    )
