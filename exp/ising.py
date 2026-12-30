"""SWEEPER with the Ising prior: belief propagation with count factors and a sparse Ising model that is fitted
to the past snapshots by pseudo-likelihood."""

from base import *


def pair_fit(X, l2, K):
    """symmetric couplings and offsets: one logistic regression for each device, selection of the K
    strongest partners, second fit with one tenth of the penalty"""
    N = X.shape[1]
    W, b = logit_fit(X, X, l2, 1 - torch.eye(N))
    J = (W + W.T) / 2
    np.fill_diagonal(J, 0)
    M = np.zeros((N, N), 'f4')
    o = np.argsort(-np.abs(J), 1)[:, :K]
    M[np.arange(N)[:, None], o] = 1
    M = np.maximum(M, M.T)
    W, b = logit_fit(X, X, l2 / 10, torch.tensor(M))
    J = (W + W.T) / 2
    np.fill_diagonal(J, 0)
    return J.astype('f4'), b.astype('f4')


class Pair:
    """Ising model as a list of directed pairs"""

    def __init__(s, J, b):
        i, j = np.nonzero(J)
        s.i, s.j = torch.tensor(i), torch.tensor(j)
        s.J = torch.tensor(J[i, j])
        s.b = torch.tensor(b)
        pos = {(a, c): k for k, (a, c) in enumerate(zip(i, j))}
        s.rev = torch.tensor([pos[(c, a)] for a, c in zip(i, j)])
        s.N = len(b)
        s.h = s.b + torch.tensor(J.sum(1)) / 2
        s.th = torch.tanh(s.J / 4)


def run(A, y, P, radio, it=60, damp=0.4, bs=250, var=None):
    """beliefs after `it` rounds, averaged over the last 15; var replaces the coefficients of the variance"""
    c = Counter(A, radio)
    out = []
    if var is not None:
        c.lik.r.data = torch.log(torch.tensor(var, dtype=torch.float32))
    with torch.no_grad():
        for q in range(0, len(y), bs):
            Y = torch.tensor(y[q : q + bs])
            B = len(Y)
            g = c.lik(Y, c.D)
            m = torch.zeros(*Y.shape, c.D)
            u = torch.zeros(B, len(P.i))
            sm = 0
            ns = 0  # u[e]: message from device i[e] to j[e]
            for t in range(it):
                tot = P.h + c.gather(m) + torch.zeros(B, P.N).index_add(1, P.j, u)
                p = torch.sigmoid((tot[:, c.ix] - m).clamp(-10, 10)) * c.ok
                n = c.message(p, g, Y)
                cav = (tot[:, P.i] - u[:, P.rev]).clamp(-20, 20)
                un = 2 * torch.atanh((P.th * torch.tanh(cav / 2)).clamp(-0.999999, 0.999999))
                m = damp * n + (1 - damp) * m
                u = damp * un + (1 - damp) * u
                if t >= it - 15:
                    sm = sm + P.h + c.gather(m) + torch.zeros(B, P.N).index_add(1, P.j, u)
                    ns += 1
            out.append((sm / ns).numpy())
    return np.concatenate(out)


def infer(P, ev, it=60, damp=0.5):
    """beliefs without counts: ev holds the evidence of each device (log-odds)"""
    h = P.h + torch.tensor(ev, dtype=torch.float32)
    u = torch.zeros(len(ev), len(P.i))
    with torch.no_grad():
        for _ in range(it):
            tot = h + torch.zeros_like(h).index_add(1, P.j, u)
            cav = (tot[:, P.i] - u[:, P.rev]).clamp(-20, 20)
            u = (1 - damp) * u + damp * 2 * torch.atanh((P.th * torch.tanh(cav / 2)).clamp(-0.999999, 0.999999))
        return (h + torch.zeros_like(h).index_add(1, P.j, u)).numpy()


def selected(n, sd=0, X=None):
    """Ising model of a network with the penalty and the number of partners that ising_clear selected"""
    o = J(f'{ONE}/ising_clear_{n}_{sd}.json')
    F = field(n)
    return Pair(*pair_fit(F['X'][F['tr']] if X is None else X, o['l2'], o['K']))
