"""python run_queries.py MODELS OUT NETWORKS REPETITIONS : queries with neighborhood groups for the stored
models of SWEEPER, belief propagation and LMMSE"""

import sys, json
from queries import *


class Independent(nn.Module):  # belief propagation with independent devices, same interface as SWEEPER
    def __init__(s, S):
        super().__init__()
        s.c = Counter(S['A'], S['radio'])
        s.c.damp.data = torch.logit(torch.tensor(0.2))
        s.a = torch.tensor(lg(np.clip(S['pi'], 0.002, 0.998)), dtype=torch.float32)

    def forward(s, y, ask=None):
        a = s.a.expand(len(y), -1)
        return a + s.c(y, a, 60, ask=ask)[0]


def lmmse_ask(S, y, X, T):  # Gaussian conditioning on the replies, next query to the device closest to the threshold
    A, Xr, mu = S['A'], S['Xr'], S['Xr'].mean(0)
    C = np.cov(Xr.T) + 1e-4 * np.eye(len(mu))
    R = np.diag(noise_var(y.mean(0), S['radio']) * 0.3)
    G = np.linalg.solve(A @ C @ A.T + R, A @ C)
    P0 = C - (A @ C).T @ G
    zt = lg(mu + (S['yv'] - A @ mu) @ G)
    th = 1 / (1 + np.exp(-tune(zt, S['Xv'])))
    W = np.zeros((T + 1, len(y)))
    for b in range(len(y)):
        x = mu + (y[b] - A @ mu) @ G
        P = P0.copy()
        done = np.zeros(len(mu), bool)
        for t in range(T + 1):
            h = x > th
            W[t, b] = (h != X[b]).sum()
            if t == T:
                break
            i = np.where(done, 9, np.abs(x - th)).argmin()
            g = P[:, i] / (P[i, i] + 1e-3)
            x = x + g * (X[b, i] - x[i])
            P = P - np.outer(g, P[i])
            done[i] = True
            x[done] = X[b, done]
    return W


if __name__ == '__main__':
    MD, OUT, FL, (a, b), FR = (
        sys.argv[1],
        sys.argv[2],
        sys.argv[3].split(','),
        map(int, sys.argv[4].split('-')),
        float((sys.argv + ['.25'])[5]),
    )
    G = int(FR * 100)
    os.makedirs(OUT, exist_ok=True)
    for sd in range(a, b + 1):
        for name in FL:
            f = f'{OUT}/queries_{name}_{sd}'
            if os.path.exists(f + '.npz') or not os.path.exists(f'{MD}/{name}_{G}_{sd}.pt'):
                continue
            t0 = time.time()
            S = setup(name, FR, sd)
            m = load_ours(S, f'{MD}/{name}_{G}_{sd}.pt')
            q = np.linspace(0, len(S['te']) - 1, 150).astype(int)
            y = np.load(f'{MD}/{name}_{G}_{sd}.npz')['y'][q]
            X = S['Xt'][q]
            D = dict(te=S['te'][q])
            T = 80  # 150 snapshots, evenly distributed in the test period
            D['k'] = X.sum(1)
            R = run_queries(m, y, X, S, T)
            D['doubt'] = R['wrong']
            D['random'] = run_queries(m, y, X, S, T, 'random')['wrong']
            D['bp'] = run_queries(Independent(S), y, X, S, T)['wrong']
            D['lmmse'] = lmmse_ask(S, y, X, T)
            np.savez_compressed(f + '.npz', **D)
            print(
                name,
                sd,
                'errors after 0, 20, 40, 80 queries',
                {k: np.round(D[k].mean(1)[[0, 20, 40, 80]], 1).tolist() for k in ('doubt', 'random', 'bp', 'lmmse')},
                f'{time.time() - t0:.0f}s',
                flush=True,
            )
