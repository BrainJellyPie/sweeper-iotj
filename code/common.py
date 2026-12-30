"""One experimental condition (network, number of groups, repetition) and the training settings that all
scripts share."""

import numpy as np, torch, time
from fields import *
from decoders import *

torch.set_num_threads(1)
RADIO = dict(L=512, snr=10.0, err=1.0)


def setup(name, frac, sd, radio=RADIO, nval=400, ntest=500, A=None):
    F = field(name)
    r = np.random.default_rng(1000 + sd)
    M = int(frac * F['N'])
    A = groups(F['P'], M, r)[0] if A is None else A
    X = F['X']
    tr = F['tr']
    Xr = X[tr]
    pick = lambda q, n, s: q[np.sort(np.random.default_rng(s).choice(len(q), min(n, len(q)), replace=False))]
    va, te = pick(F['va'], nval, 1), pick(F['te'], ntest, 2)
    meas = lambda x, B, q: meas_fast(x, A if B is None else B, q, radio['L'], radio['snr'], radio['err'])
    wave = lambda x, q, R=radio, B=None: meas_wave(x, A if B is None else B, q, R['L'], R['snr'], R['err'])
    return dict(
        F=F,
        name=name,
        frac=frac,
        sd=sd,
        A=A,
        M=len(A),
        N=F['N'],
        P=F['P'],
        Xr=Xr,
        tr=tr,
        pi=Xr.mean(0),
        va=va,
        te=te,
        Xv=X[va],
        Xt=X[te],
        yv=meas(X[va], None, np.random.default_rng(7 + sd)),
        meas=meas,
        wave=wave,
        radio=radio,
        gap=F['day'],
        yr=meas(Xr, None, np.random.default_rng(5 + sd)),
    )


NETS = dict(MLP=MLP, LISTA=LISTA, LDAMP=LDAMP, GNN=GNN, Former=Former, NeuralBP=NeuralBP, NEBP=NEBP)


def train(S, cls, seed=None, steps=1500, lr=3e-3, ck=None, **kw):
    """trains one decoder; ck: options of the decoder, kw: options of the training"""
    seed = S['sd'] if seed is None else seed
    torch.manual_seed(seed)
    ck = dict(ck or {})
    if cls in (Sweeper, NeuralBP, NEBP):
        ck['radio'] = S['radio']
    if cls in (GNN, Former, NEBP):
        kw.setdefault('bs', 32)
    if cls is Sweeper:  # settings of SWEEPER, selected with validation snapshots; options that are passed replace them
        ck = {**FINAL, **ck}
        kw = {**dict(combine=0.5, P_=S['P']), **kw}
        steps, lr = kw.pop('steps_', 900), kw.pop('lr_', 6e-3)
    m = cls(S['A'], S['pi'], **ck)
    return fit(m, S['Xr'], S['meas'], seed, steps=steps, lr=lr, **kw)


def predict(m, y, bs=250, **kw):
    with torch.no_grad():
        return np.concatenate(
            [
                m(
                    torch.tensor(y[i : i + bs]),
                    **{k: (v[i : i + bs] if hasattr(v, '__len__') else v) for k, v in kw.items()}
                ).numpy()
                for i in range(0, len(y), bs)
            ]
        )


FINAL = dict(tie=True, edge=1, relay=16)


def load_ours(S, f):
    """a stored model of SWEEPER; the groups must be the ones that it was trained for"""
    q = torch.load(f, weights_only=False)
    assert (q['A'] == S['A']).all()
    m = Sweeper(S['A'], S['pi'], radio=S['radio'], **FINAL)
    m.load_state_dict(q['state'])
    return m.eval()


LR = dict(
    MLP=1e-3, LISTA=1e-3, LDAMP=3e-3, GNN=3e-3, Former=6e-3, NeuralBP=1e-2, NEBP=1e-2
)  # learning rates of the baselines, selected with the validation snapshots of LA and Bay
