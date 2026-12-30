"""python tasks.py TASK:NETWORK[:REPETITION] ... : trains and evaluates one condition for each argument and
writes runs/one/TASK_NETWORK_REPETITION.json; results that exist are skipped"""

import sys

from base import *
import protocol as pr
import queries as aq
from impairments import ONE_RECEIVER, NEIGHBORHOOD, CONDITIONS, adapt, evaluate, meas_common, wave, wave_common
from ising import infer, pair_fit, Pair, run, selected


def note(*a):
    print('  ', *a, flush=True)


# ---------------------------------------------------------------- one receiver: accuracy (Tables S-III to S-VII, Fig. 2)
def clear(n, sd=0):
    """clear signal: SWEEPER with the neural prior, GNN and learned AMP; the first repetition also with 10
    groups per 100 devices"""
    out = {}
    for fr in ((0.25, 0.1) if sd == 0 else (0.25,)):
        S, yt = one_receiver(n, sd, fr)
        for k in ('Ours', 'GNN', 'LDAMP'):
            m = fitted(S, k)
            out[f'{k}_{fr}'] = scored(S, m, yt)
            note(fr, k, round(out[f'{k}_{fr}']['f1'], 1))
            if k == 'Ours':
                keep(m, S, 'clear', n, sd, fr)
    return out


def classical(S, yt):
    """LMMSE and belief propagation; returns the log-odds of the validation and test snapshots"""
    Y = np.concatenate([S['yv'], yt])
    nv = len(S['yv'])
    a, b = lg(lmmse(S['A'], Y, S['Xr'], S['radio'], 0.3)), bp(S['A'], Y, S['pi'], S['radio'], 100, 0.2)
    return {'LMMSE': (a[:nv], a[nv:]), 'BP': (b[:nv], b[nv:])}


def clear2(n, sd=0):
    """clear signal: LMMSE, belief propagation and deep QGT, with 25 groups per 100 devices also
    neural-enhanced BP and neural BP"""
    out = {}
    for fr in ((0.25, 0.1) if sd == 0 else (0.25,)):
        S, yt = one_receiver(n, sd, fr)
        out.update({f'{k}_{fr}': put(S, *z) for k, z in classical(S, yt).items()})
        for k in ('MLP', 'NEBP', 'NeuralBP') if fr > 0.2 else ('MLP',):
            out[f'{k}_{fr}'] = scored(S, fitted(S, k), yt)
    note({k: round(v['f1'], 1) for k, v in out.items()})
    return out


def ising_study(S, yt):
    """selects the penalty and the number of partners with the validation snapshots and evaluates the
    Ising prior"""
    best = None
    log = []
    for l2 in (0.1, 0.3):
        for K in (6, 10):
            P = Pair(*pair_fit(S['Xr'], l2, K))
            z = run(S['A'], S['yv'], P, S['radio'])
            v = 100 * float(f1s(z, S['Xv'], tune(z, S['Xv'])).mean())
            log.append((l2, K, round(v, 2)))
            if best is None or v > best[0]:
                best = (v, l2, K, P, z)
    v, l2, K, P, zv = best
    o = dict(PairBP=put(S, zv, run(S['A'], yt, P, S['radio'])), l2=l2, K=K, log=log, edges=len(P.i) // 2)
    note('Ising prior', l2, K, round(o['PairBP']['f1'], 1))
    return o


def ising_clear(n, sd=0):
    return ising_study(*one_receiver(n, sd))


def ising_weak(n, sd=0):
    return ising_study(*one_receiver(n, sd, radio=LOW))


def ising_local(n, sd=0):
    S = setup(n, 0.25, sd)
    return ising_study(S, S['wave'](S['Xt'], np.random.default_rng(500 + sd)))


def rates(n, sd=0):
    """other learning rates of four baselines"""
    S, yt = one_receiver(n, sd)
    out = {}
    for k, fs in (
        ('GNN', (0.33, 3.0, 9.0)),
        ('NeuralBP', (0.33, 3.0, 9.0)),
        ('LDAMP', (0.33, 3.0, 9.0, 27.0, 81.0)),
        ('MLP', (0.33, 3.0, 9.0)),
    ):
        for f in fs:
            out[f'{k}_{f}'] = o = scored(S, fitted(S, k, f), yt)
            note(k, '%.2g' % (LR[k] * f), 'validation %.1f, test %.1f' % (o['val'], o['f1']))
    return out


def queried(S, m, yt, T):
    """first estimate and T queries for the 150 snapshots of the study of slots"""
    o = scored(S, m, yt)
    q = study(S['te'])
    w = aq.run_queries(m, yt[q], S['Xt'][q], S, T)
    note(
        S['radio']['L'],
        'symbols, F1 %.1f, errors after 0, 20, 40, 80 queries' % o['f1'],
        np.round(w['wrong'].mean(1)[[0, 20, 40, 80]], 2),
    )
    return dict(
        first=o,
        wrong=w['wrong'].tolist(),
        f1=np.round(w['f1'], 4).tolist(),
        k=S['Xt'][q].sum(1).tolist(),
        M=S['M'],
        N=S['N'],
    )


def weak(n, sd=0):
    """weak signal (0 dB, 128 symbols): SWEEPER and individual queries, 25 and (first repetition) 10
    groups per 100 devices"""
    out = {}
    for fr in ((0.1, 0.25) if sd == 0 else (0.25,)):
        S, yt = one_receiver(n, sd, fr, LOW)
        m = train(S, Sweeper)
        out[str(fr)] = queried(S, m, yt, 120)
        keep(m, S, 'weak', n, sd, fr)
    return out


def shorter(n, sd, L):
    S, yt = one_receiver(n, sd, radio=dict(LOW, L=L))
    return {str(L): queried(S, train(S, Sweeper), yt, 120)}


def short32(n, sd=0):
    return shorter(n, sd, 32)


def short16(n, sd=0):
    return shorter(n, sd, 16)


def weak2(n, sd=0):
    """weak signal: baselines and the average of two of them, chosen with its weight by the validation
    snapshots (needs the models of `weak`)"""
    S, yt = one_receiver(n, sd, radio=LOW)
    Z = classical(S, yt)
    nv = len(S['yv'])
    for k in ('GNN', 'LDAMP', 'MLP'):
        m = fitted(S, k)
        Z[k] = (predict(m, S['yv']), predict(m, yt))
    out = {k: put(S, *z) for k, z in Z.items()}
    out['Ours'] = scored(S, stored('weak', n, sd, radio=LOW)[1], yt)
    K = list(Z)
    best = None
    for i, a in enumerate(K):
        for b in K[i + 1 :]:
            for w in np.arange(0.1, 0.95, 0.1):
                z = [w * p + (1 - w) * q for p, q in zip(Z[a], Z[b])]
                v = float(f1s(z[0], S['Xv'], tune(z[0], S['Xv'])).mean())
                if best is None or v > best[0]:
                    best = (v, a, b, float(w), z)
    out['Average'] = {**put(S, *best[4]), 'pair': [best[1], best[2]], 'w': best[3]}
    for k in ('NEBP', 'NeuralBP'):
        out[k] = scored(S, fitted(S, k), yt)
    note({k: round(v['f1'], 1) for k, v in out.items()}, out['Average']['pair'])
    return out


# ---------------------------------------------------------------- one receiver: impairments, histories, parts (Tables S-XII, S-XVI, S-XIX, S-XXII, Figs. 4 and 5)
def common(n, sd=0):
    """weak signal, power control error of a device common to all of its slots, and an inaccurate noise
    level (needs the models of `weak`)"""
    S0, _ = one_receiver(n, sd, radio=LOW)
    A = S0['A']
    P = Pair(*pair_fit(S0['Xr'], 0.3, 6))
    out = {}
    for err in ((1.0, 3.0) if n in ('LA', 'Bavaria') else (1.0,)):
        R = dict(LOW, err=err)
        S = setup(n, 0.25, sd, R, A=A)
        meas = meas_common(A, R)
        S = {**S, 'meas': meas, 'yv': meas(S['Xv'], None, np.random.default_rng(7 + sd))}
        yt = wave_common(S['Xt'], A, np.random.default_rng(600 + sd), R)
        nv = len(S['yv'])
        Y = np.concatenate([S['yv'], yt])
        if err == 1.0:
            m = stored('weak', n, sd, radio=LOW)[1]
            o = out['unchanged'] = scored(S, m, yt)
            for b in (-0.5, 0.5):
                out[f'noise{b}'] = float(
                    100
                    * f1s(
                        predict(m, wave_common(S['Xt'], A, np.random.default_rng(600 + sd), R, b)), S['Xt'], o['th']
                    ).mean()
                )
        z = run(A, Y, P, S['radio'])
        out[f'PairBP_{err}'] = put(S, z[:nv], z[nv:])
        z = bp(A, Y, S['pi'], S['radio'], 100, 0.2)
        out[f'BP_{err}'] = put(S, z[:nv], z[nv:])
        for k in ('Ours', 'GNN', 'LDAMP'):
            out[f'{k}_{err}'] = scored(S, fitted(S, k), yt)
    note({k: round(v if isinstance(v, float) else v['f1'], 1) for k, v in out.items()})
    return out


def impaired(n, sd=0):
    """training with varying impairments, one receiver"""
    S, _ = adapt(one_receiver(n, sd)[0], sd)
    return evaluate(S, {k: fitted(S, k) for k in ('Ours', 'GNN', 'LDAMP', 'MLP')}, sd, ONE_RECEIVER)


def impaired_local(n, sd=0):
    """training with varying impairments, neighborhood groups; LMMSE uses the empirical covariance of
    impaired measurements and states"""
    S, many = adapt(setup(n, 0.25, sd), sd)
    M = {k: fitted(S, k) for k in ('Ours', 'MLP', 'LDAMP', 'GNN')}
    Z, X = many(S['Xr'], 200), S['Xr']
    mz, mx = Z.mean(0), X.mean(0)
    W = np.linalg.solve(np.cov(Z.T) + 1e-2 * np.eye(Z.shape[1]), (Z - mz).T @ (X - mx) / len(Z))
    R = evaluate(S, M, sd, NEIGHBORHOOD)
    g = lambda y: lg(mx + (y - mz) @ W)
    th = tune(g(S['yv']), S['Xv'])
    for r in R:
        r['f1']['LMMSE'] = float(
            100
            * f1s(
                g(wave(S['Xt'], S['A'], np.random.default_rng(900 + sd), **CONDITIONS[r['cond']])), S['Xt'], th
            ).mean()
        )
    return R


def ising_impaired(n, sd=0):
    """Ising prior and belief propagation whose likelihood is fitted to past counts with the same mixture
    of impairments"""
    S0, _ = one_receiver(n, sd)
    S, many = adapt(S0, sd)
    yr = many(S['Xr'])
    A = S['A']
    var = fit_variance(yr, S['Xr'] @ A.T, 50, [2.5e-3, 1e-4, 1e-4])
    P = selected(n, sd)
    R = []
    dec = dict(
        PairBP=lambda y: run(A, y, P, S['radio'], var=var),
        BP=lambda y: bp(A, y, S['pi'], S['radio'], 100, 0.2, var=var),
    )
    th = {k: tune(d(S['yv']), S['Xv']) for k, d in dec.items()}
    for c in ONE_RECEIVER:
        y = wave(S['Xt'], A, np.random.default_rng(900 + sd), **CONDITIONS[c])
        R.append(dict(cond=c, f1={k: 100 * float(f1s(d(y), S['Xt'], th[k]).mean()) for k, d in dec.items()}))
        note(c, R[-1]['f1'])
    return R


def ising_known(n, sd=0):
    """Ising prior whose likelihood and threshold are adapted to the condition of the test"""
    S, _ = one_receiver(n, sd)
    A = S['A']
    P = selected(n, sd)
    R = []
    for c in ONE_RECEIVER:
        yv = wave(S['Xv'], A, np.random.default_rng(300 + sd), **CONDITIONS[c])
        var = fit_variance(yv, S['Xv'] @ A.T, 30, [1e-3, 1e-4, 1e-4])
        th = tune(run(A, yv, P, S['radio'], var=var), S['Xv'])
        z = run(A, wave(S['Xt'], A, np.random.default_rng(900 + sd), **CONDITIONS[c]), P, S['radio'], var=var)
        R.append(dict(cond=c, f1=100 * float(f1s(z, S['Xt'], th).mean())))
        note(c, round(R[-1]['f1'], 1))
    return R


def history(n, sd=0):
    """only the most recent past snapshots"""
    out = {}
    for q in (0.03, 0.1, 0.3):
        S, yt = one_receiver(n, sd)
        k = int(q * len(S['Xr']))
        Xr = S['Xr'][-k:]
        S = {**S, 'Xr': Xr, 'pi': Xr.mean(0)}
        nv = len(S['yv'])
        Y = np.concatenate([S['yv'], yt])
        z = run(S['A'], Y, Pair(*pair_fit(Xr, 0.3, 6)), S['radio'])
        out[f'PairBP_{q}'] = put(S, z[:nv], z[nv:])
        z = bp(S['A'], Y, S['pi'], S['radio'], 100, 0.2)
        out[f'BP_{q}'] = put(S, z[:nv], z[nv:])
        for d in ('Ours', 'GNN'):
            out[f'{d}_{q}'] = scored(S, fitted(S, d), yt)
        note(q, k, {a: round(v['f1'], 1) for a, v in out.items() if a.endswith(str(q))})
    return out


def removal(n, sd=0):
    """one part removed, remaining model trained in the same way"""
    S, yt = one_receiver(n, sd)
    out = {}
    for nm, kw in {
        'no learned prior': dict(ck=dict(parts='count', relay=0)),
        'one round': dict(ck=dict(rounds=1)),
        'equal share': dict(ck=dict(parts='prior')),
        'no combined events': dict(combine=0.0),
    }.items():
        out[nm] = scored(S, train(S, Sweeper, **kw), yt)
        note(nm, round(out[nm]['f1'], 1))
    return out


def cell(n, sd=0):
    """receivers that hear at most 60 neighbors, randomized groups inside each cell"""
    F = field(n)
    A = cell_groups(F['P'], 0.25, np.random.default_rng(3000 + sd))
    S = setup(n, 0.25, sd, A=A)
    yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
    out = {k: scored(S, fitted(S, k), yt) for k in ('Ours', 'GNN', 'LDAMP')}
    note({k: round(v['f1'], 1) for k, v in out.items()})
    return {**out, 'cells': len(cells(F['P'])), 'M': len(A)}


# ---------------------------------------------------------------- neighborhood groups (Tables S-XVIII, S-XXI, S-XXIV)
class WithPrev(nn.Module):
    """SWEEPER whose prior depends on the states one interval earlier as well"""

    def __init__(s, A, pi, **ck):
        super().__init__()
        s.m = Sweeper(A, pi, **ck)
        s.c = nn.Parameter(torch.tensor([-1.5, 3.0]))

    def forward(s, y, p):
        return s.m(y, known=s.c[0] + s.c[1] * p, allout=True)


def earlier(n, sd=0, steps=900, lr=6e-3):
    """neighborhood groups, states of one interval earlier known; training as in decoders.fit with pairs
    of successive snapshots"""
    S = setup(n, 0.25, sd)
    X = S['F']['X']
    tr = S['tr'][S['tr'] > 0]
    torch.manual_seed(sd)
    m = WithPrev(S['A'], S['pi'], radio=S['radio'], **FINAL)
    r = np.random.default_rng(sd)
    o = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-3)
    sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps, pct_start=0.15)
    P = list(m.parameters())
    ema = [p.detach().clone() for p in P]
    t0 = time.time()
    for k in range(steps):
        i, j = tr[r.integers(0, len(tr), 64)], tr[r.integers(0, len(tr), 64)]
        L = X.shape[1]
        z = np.stack([X[i], X[i - 1]], 1)
        z2 = np.stack([X[j], X[j - 1]], 1)
        th = r.random(64) * 2 * np.pi
        d = np.cos(th)[:, None] * S['P'][:, 0] + np.sin(th)[:, None] * S['P'][:, 1]
        c = d[np.arange(64), r.integers(0, L, 64)]
        cut = ((d > c[:, None]) & (r.random(64) < 0.5)[:, None])[:, None]
        z = np.where(cut, z2, z).astype('f4')
        x = z[:, 0]
        q = m(torch.from_numpy(S['meas'](x, None, r)), torch.from_numpy(z[:, 1]))
        w = np.linspace(0.2, 1, len(q))
        xt = torch.from_numpy(x)
        l = (
            sum(
                a * nn.functional.binary_cross_entropy_with_logits(v, xt, reduction='none').sum(1).mean()
                for a, v in zip(w, q)
            )
            / w.sum()
        )
        o.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(P, 20.0)
        o.step()
        sc.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, P, 0.01 if k > 100 else 0.1)
    with torch.no_grad():
        [p.copy_(e) for p, e in zip(P, ema)]
    g = lambda y, p: np.concatenate(
        [
            m(torch.tensor(y[i : i + 250]), torch.tensor(p[i : i + 250]))[-1].detach().numpy()
            for i in range(0, len(y), 250)
        ]
    )
    yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
    out = put(S, g(S['yv'], X[S['va'] - 1]), g(yt, X[S['te'] - 1]))
    a, b = X[S['te'] - 1], S['Xt']
    last = 100 * float((2 * (a * b).sum(1) / (a.sum(1) + b.sum(1) + 1e-9)).mean())
    print(
        'SWEEPER with the earlier states %.1f, earlier states alone %.1f' % (out['f1'], last),
        f'{time.time() - t0:.0f}s',
        flush=True,
    )
    return dict(Ours=out, last=last)


class WithQueries:
    """interface m(y, ask=...) for baselines: a reply shifts the prior of the queried device and, in the
    GNN, forms a group of one"""

    def __init__(s, m, S, kind):
        s.m, s.S, s.kind = m, S, kind
        s.lik = CountLikelihood(**S['radio'])

    def __call__(s, y, ask=None):
        m = s.m
        N = s.S['N']
        if ask is None:
            return m(y)
        jx, jo, jy = ask
        jx, jo = jx[..., 0], jo[..., 0]
        with torch.no_grad():
            if s.kind == 'GNN':
                B = len(y)
                E = torch.zeros(B, jx.shape[1], N).scatter_(2, jx[..., None], jo[..., None])
                A = torch.cat([m.A.expand(B, -1, -1), E], 1)
                yy = torch.cat([y, jy], 1)
                d = A.sum(2).clamp(min=1)
                x = m.e.expand(B, -1, -1)
                g = m.i(torch.stack([yy / 4, yy / d], -1))
                An = A / d[..., None]
                Ac = (A / A.sum(1, keepdim=True).clamp(min=1)).transpose(1, 2)
                for k in range(m.T):
                    g = g + m.u[2 * k](torch.cat([g, An @ x], 2))
                    x = x + m.u[2 * k + 1](torch.cat([x, Ac @ g], 2))
                L = torch.log(s.lik(jy, 1))
                h = torch.zeros(B, N).scatter_add_(1, jx, (L[..., 1] - L[..., 0]).clamp(-10, 10) * jo)
                return m.o(x)[..., 0] + m.b + h
            L = torch.log(s.lik(jy, 1))
            h = torch.zeros(len(y), N).scatter_add_(1, jx, (L[..., 1] - L[..., 0]).clamp(-10, 10) * jo)
            old = m.pi
            del m._parameters['pi']
            m.pi = old + h
            try:
                if s.kind == 'NEBP':
                    m.pi = Shift(old + h)
                    z = m(y)
                else:
                    z = m(y)
            finally:
                del m.pi
                m.register_parameter('pi', old)
            return z


class Shift:
    def __init__(s, t):
        s.t = t

    def expand(s, *a):
        return s.t


def asked(n, sd=0, T=80):
    """individual queries with three baselines, clear signal (needs the models in runs/ours)"""
    S = setup(n, 0.25, sd)
    q = study(S['te'])
    y = np.load(f'{RUNS}/ours/{n}_25_{sd}.npz')['y'][q]
    X = S['Xt'][q]
    out = {}
    for k in ('LDAMP', 'GNN', 'NEBP'):
        w = aq.run_queries(WithQueries(fitted(S, k), S, k), y, X, S, T)
        out[k] = dict(wrong=w['wrong'].tolist(), f1=np.round(w['f1'], 4).tolist())
        note(k, 'errors after 0, 20, 40, 80 queries', np.round(w['wrong'].mean(1)[[0, 20, 40, 80]], 2))
    return out


def outages(n, sd=0):
    """neighborhood groups, baselines with a second input that marks the receivers out of service"""
    S = setup(n, 0.25, sd)
    yt = S['wave'](S['Xt'], np.random.default_rng(500 + sd))
    M = S['M']
    base = S['meas']
    two = lambda y, on: np.concatenate([y * on, 4 * on], 1).astype('f4')
    out = {k: [] for k in ('MLP', 'LDAMP', 'GNN')}
    meas = lambda x, B, r: (lambda y: two(y, (r.random(y.shape) >= r.random((len(y), 1)) * 0.6).astype('f4')))(
        base(x, B, r)
    )
    S2 = {**S, 'meas': meas}

    class MLP2(MLP):
        def __init__(s, A, pi):
            super().__init__(np.concatenate([A, A]), pi)

    class LD2(LDAMP):
        def forward(s, z_):
            y, on = z_[:, :M], z_[:, M:] / 4
            z = s.pi.expand(len(y), -1)
            x = torch.sigmoid(z)
            for g, u, w in zip(s.g, s.u, s.w):
                r = x + u * ((y - x @ s.A.T) * on) @ s.B.T
                z = s.pi + w * r + g(torch.cat([r, x], 1))
                x = torch.sigmoid(z)
            return z

    class GN2(GNN):
        def forward(s, z_):
            y, on = z_[:, :M], z_[:, M:] / 4
            d = s.A.sum(1)
            x = s.e.expand(len(y), -1, -1)
            g = s.i(torch.stack([y / 4, y / d], -1)) * on[..., None]
            An = s.A / d[:, None]
            A2 = on[:, :, None] * s.A
            Ac = (A2 / A2.sum(1, keepdim=True).clamp(min=1)).transpose(1, 2)
            for k in range(s.T):
                g = (g + s.u[2 * k](torch.cat([g, An @ x], 2))) * on[..., None]
                x = x + s.u[2 * k + 1](torch.cat([x, Ac @ g], 2))
            return s.o(x)[..., 0] + s.b

    for k, c in (('MLP', MLP2), ('LDAMP', LD2), ('GNN', GN2)):
        t = time.time()
        m = train(S2, c, lr=LR[k], P_=S['P'], combine=0.5)
        for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            on = lambda y, s: (
                (np.random.default_rng(s).random((1, y.shape[1])) >= q).astype('f4').repeat(len(y), 0)
                if q
                else np.ones_like(y)
            )
            v = []
            for rep in range(4 if q else 1):
                zv, zt = predict(m, two(S['yv'], on(S['yv'], 40 + rep))), predict(m, two(yt, on(yt, 40 + rep)))
                v.append(100 * score(zt, S['Xt'], tune(zv, S['Xv']))[0])
            out[k].append(float(np.mean(v)))
        print(k, np.round(out[k], 1), f'{time.time() - t:.0f}s', flush=True)
    return out


def undisturbed(n, sd=0):
    """neighborhood groups: SWEEPER (model in runs/ours) and learned AMP, trained for slots without
    impairments, under impairments (Section S-VII)"""
    S = setup(n, 0.25, sd)
    return evaluate(
        S, {'Ours': load_ours(S, f'{RUNS}/ours/{n}_25_{sd}.pt'), 'LDAMP': fitted(S, 'LDAMP')}, sd, NEIGHBORHOOD
    )


def unused(n, sd=3):
    """neighborhood groups: 500 test snapshots that no other evaluation uses, new groups and measurements
    (Section S-V)"""
    S = setup(n, 0.25, sd)
    te = S['F']['te']
    old = set(S['te'].tolist())
    te = np.sort(np.random.default_rng(77).choice(np.array([t for t in te if t not in old]), 500, replace=False))
    X = S['F']['X'][te]
    S = {**S, 'te': te, 'Xt': X}
    yt = S['wave'](X, np.random.default_rng(500 + sd))
    out = {k: scored(S, fitted(S, k), yt) for k in ('Ours', 'GNN')}
    note({k: round(v['f1'], 1) for k, v in out.items()})
    return out


# ---------------------------------------------------------------- slots and time (Tables S-XXVI, S-XXVII, S-XXXI)
def queries_only(n, sd=0, B=150):
    """queries without a counting phase: the Ising prior infers the other states; order by uncertainty or
    random; weak signal"""
    S, _ = one_receiver(n, sd, radio=LOW)
    X = S['Xt'][study(S['te'], B)]
    N = S['N']
    P = selected(n, sd)
    v0 = 1.0
    a = np.log(10) / 10
    out = {}
    r0, r1, r2 = v0**2 / 128 + 2.5e-3, np.exp(a * a) - 1 + 2 * v0 / 128 + 1e-4, 1 / 128
    g = lambda y, c: np.exp(-0.5 * (y - c) ** 2 / (r0 + r1 * c + r2 * c * c)) / np.sqrt(r0 + r1 * c + r2 * c * c) + 1e-6
    for rule in ('doubt', 'random'):
        r = np.random.default_rng(sd)
        ev = np.zeros((B, N), 'f4')
        ask = np.zeros((B, N), int)
        u = torch.zeros(B, len(P.i))
        Fs, W = [], []
        b = np.arange(B)
        for t in range(N + 1):
            with torch.no_grad():
                h = P.h + torch.tensor(ev)
                for _ in range(40 if t == 0 else 12):
                    tot = h + torch.zeros(B, N).index_add(1, P.j, u)
                    cav = (tot[:, P.i] - u[:, P.rev]).clamp(-20, 20)
                    u = 0.5 * u + 0.5 * 2 * torch.atanh((P.th * torch.tanh(cav / 2)).clamp(-0.999999, 0.999999))
                z = (h + torch.zeros(B, N).index_add(1, P.j, u)).numpy()
            Fs.append(f1s(z, X))
            W.append(((z > 0) != X).sum(1))
            if t == N:
                break
            s = -np.abs(z) if rule == 'doubt' else r.random((B, N))
            s = np.where(ask >= (3 if rule == 'doubt' else 1), -1e9, s)
            j = s.argmax(1)
            y = aq.measure(X[b, j].astype(int), r, LOW)
            ev[b, j] += np.log(g(y, 1.0) / g(y, 0.0))
            ask[b, j] += 1
        Fs, W = np.array(Fs), np.array(W)
        out[rule] = dict(f1=np.round(Fs, 4).tolist(), wrong=W.tolist())
        note(
            rule,
            'F1 after 10, 25, 50, 100 slots per 100 devices',
            np.round(100 * Fs.mean(1)[[int(N * v) for v in (0.1, 0.25, 0.5, 1.0)]], 1),
        )
    return {**out, 'k': X.sum(1).tolist(), 'N': N}


def aloha(n, sd=0):
    """coded ALOHA whose decoded alarms are completed by the Ising prior; `need`: packets until an F1
    score of 90 % without the prior"""
    P = selected(n, sd)
    S = setup(n, 0.25, sd)
    X = S['Xt'][study(S['te'])].astype(int)
    N = S['N']
    r = np.random.default_rng(5)
    k = X.sum(1)
    od = [r.permutation(np.where(x > 0)[0]) for x in X]
    need = np.ceil(0.9 / 1.1 * k).astype(int)
    best = need.copy()
    done = np.zeros(len(X), bool)
    for q in np.linspace(0, 1, 26)[:-1]:
        m = np.floor(q * need).astype(int)
        ev = np.zeros((len(X), N), 'f4')
        for i in range(len(X)):
            ev[i, od[i][: m[i]]] = 30.0
        hit = (f1s(infer(P, ev), X, 0.0) >= 0.9 - 1e-9) & ~done
        best[hit] = m[hit]
        done |= hit
    s0 = np.array([pr.irsa(int(c), r, int(a)) for c, a in zip(k, need)])
    s1 = np.array([pr.irsa(int(c), r, int(a)) if a else 0 for c, a in zip(k, best)])
    note('slots', round(s0.mean(), 1), 'with the prior', round(s1.mean(), 1))
    return dict(k=k.tolist(), N=N, need=need.tolist(), best=best.tolist(), slots=s0.tolist(), slots_prior=s1.tolist())


def energy_test(L, r):
    """log-likelihood ratio of the measured energy in a polling slot with L symbols, 0 dB"""
    rad = dict(LOW, L=L)
    y0 = aq.measure(np.zeros(4000, int), r, rad)
    y1 = aq.measure(np.ones(4000, int), r, rad)
    m0, v0, m1, v1 = y0.mean(), y0.var(), y1.mean(), y1.var()
    return rad, lambda y: -0.5 * np.log(v1 / v0) - 0.5 * (y - m1) ** 2 / v1 + 0.5 * (y - m0) ** 2 / v0


def polling(n, sd=0):
    """polling with an energy receiver and simulated decisions for several slot lengths until an F1 score
    of 90 %; first: polled devices, again: repeated polls"""
    F = field(n)
    X = setup(n, 0.25, sd)['Xt']
    X = X[study(X)].astype(int)
    N = X.shape[1]
    pi = np.clip(F['X'][F['tr']].mean(0), 0.002, 0.998)
    out = {}
    for L in (8, 16, 24, 32, 48, 64, 96, 128):
        r = np.random.default_rng(5)
        rad, llr = energy_test(L, r)
        T = []
        for x in X:
            z = np.log(pi / (1 - pi))
            od = r.permutation(N)
            Y = llr(aq.measure(x[od], r, rad))
            h = np.zeros(N, bool)
            good = lambda: 2 * (h & (x > 0)).sum() / (h.sum() + x.sum()) >= 0.9 - 1e-9
            first = None
            again = 0
            for t, (j, l) in enumerate(zip(od, Y)):
                h[j] = z[j] + l > 0
                z[j] += l
                if (x[j] or h[j]) and good():
                    first = t + 1
                    break
            if first is None:
                first = N
                while again < 3 * N:
                    j = np.argmin(np.abs(z))
                    z[j] += llr(aq.measure(np.array([x[j]]), r, rad))[0]
                    h = z > 0
                    again += 1
                    if good():
                        break
            T.append((first, again))
        out[str(L)] = T
        note(L, 'symbols: polled devices and repeated polls', np.mean(T, 0).round(1))
    return dict(T=out, k=X.sum(1).tolist(), N=N)


def strong_error(n, sd=0):
    """time of SWEEPER with a common power control error of 3 dB, weak signal"""
    S0, _ = one_receiver(n, sd, radio=LOW)
    A = S0['A']
    R = dict(LOW, err=3.0)
    S = setup(n, 0.25, sd, R, A=A)
    meas = meas_common(A, R)
    S = {**S, 'meas': meas, 'yv': meas(S['Xv'], None, np.random.default_rng(7 + sd))}
    m = train(S, Sweeper)
    q = study(S['te'])
    w = aq.run_queries(m, wave_common(S['Xt'][q], A, np.random.default_rng(600 + sd), R), S['Xt'][q], S, 120)
    note('errors', np.round(w['wrong'].mean(1)[[0, 20, 40, 80]], 2))
    return {
        '0.25': dict(
            wrong=w['wrong'].tolist(),
            f1=np.round(w['f1'], 4).tolist(),
            k=S['Xt'][q].sum(1).tolist(),
            M=S['M'],
            N=S['N'],
        )
    }


if __name__ == '__main__':
    for job in sys.argv[1:]:
        task, n, sd = (job.split(':') + ['0'])[:3]
        f = f'{ONE}/{task}_{n}_{sd}.json'
        if os.path.exists(f):
            continue
        print(job, flush=True)
        t0 = time.time()
        r = globals()[task](n, int(sd))
        json.dump(r, open(f, 'w'))
        print(job, f'{time.time() - t0:.0f} s', flush=True)
