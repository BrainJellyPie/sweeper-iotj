"""Snapshots of the six networks, neighborhood groups and the radio model.

Roads: METR-LA (LA) and PEMS-BAY (Bay); rivers: Bavaria and EastGermany of the CausalRivers collection;
telecommunication: Telecom439 and Telecom474 of the PCIC 2021 alarm logs.
A snapshot holds the states of all devices at one instant."""

import os, numpy as np, pandas as pd

D = os.environ.get('SWEEPER_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
FIELDS = ['LA', 'Bay', 'Bavaria', 'EastGermany', 'Telecom439', 'Telecom474']


def _speeds(name):
    import tables

    f = f'{D}/traffic/' + ('metr-la.h5' if name == 'LA' else 'pems-bay.h5')
    h = tables.open_file(f)
    g = h.root._f_list_nodes()[0]
    V = g.block0_values[:].astype(float)
    cols = [c.decode() if isinstance(c, bytes) else str(c) for c in g.axis0[:]]
    h.close()
    V = V[::3]
    V[V < 1] = np.nan  # one value each 15 min; zero marks a missing value
    return V, cols


def gaps(name):
    """road data: snapshots in which more than half of the values are missing"""
    return np.isnan(_speeds(name)[0]).mean(1) > 0.5


def _traffic(name):
    V, cols = _speeds(name)
    L = pd.read_csv(
        f"{D}/traffic/{'graph_sensor_locations.csv' if name == 'LA' else 'graph_sensor_locations_bay.csv'}",
        header=0 if name == 'LA' else None,
    ).iloc[:, -3:]
    L.columns = ['id', 'la', 'lo']
    L.index = L.id.astype(int).astype(str)
    P = L.loc[cols, ['la', 'lo']].values
    n = int(0.6 * len(V))
    free = np.nanpercentile(V[:n], 85, axis=0)  # free-flow speed from the training period only
    return V < 0.62 * free, P, 96


def _river(name):
    q = pd.read_pickle(f"{D}/rivers/{'bavaria' if name == 'Bavaria' else 'east_germany'}_1h.pkl").iloc[
        ::3
    ]  # one value each 3 h
    m = pd.read_csv(
        f"{D}/rivers/product/rivers_meta_{'bavaria' if name == 'Bavaria' else 'east_germany'}.csv"
    ).set_index('ID')
    n = int(0.6 * len(q))
    tr = q.iloc[:n]
    q.columns = q.columns.astype(int)
    ok = (
        (q.iloc[:n].isna().mean().values < 0.2)
        & (q.iloc[n:].isna().mean().values < 0.2)
        & ((tr.quantile(0.95) > tr.quantile(0.5) * 1.05).values)
    )
    q = q.loc[:, ok]
    X = (q > q.iloc[:n].quantile(0.95)).values  # above the 95 % quantile of the gauge in the training period
    return X, m.loc[q.columns, ['X', 'Y']].values.astype(float), 8


def _telecom(name):
    n = '24V_439N_Microwave' if name == 'Telecom439' else '25V_474N_Microwave'
    a = pd.read_csv(f'{D}/alarm/x_{n}/{n}/Alarm.csv')
    G = np.load(f'{D}/alarm/x_{n}/{n}/Topology.npy')
    w = (a.start_timestamp // 60).values
    X = np.zeros((8640, len(G)), bool)
    for lag in range(5):
        u = w + lag
        X[u[u < 8640], a.device_id.values[u < 8640]] = True  # in alarm in the minute of an entry and in the next four
    return X, _layout(G), 1440


def _layout(G):
    """positions for a network of which only the links are known: Kamada-Kawai layout for each connected
    part, the parts side by side"""
    import networkx as nx

    g = nx.from_numpy_array((G > 0).astype(int))
    P = np.zeros((len(G), 2))
    placed = []
    for c in sorted(nx.connected_components(g), key=lambda c: (-len(c), min(c))):
        s = g.subgraph(sorted(c))
        r = np.sqrt(len(c)) * 1.0
        q = np.zeros((1, 2)) if len(c) == 1 else np.array(list(nx.kamada_kawai_layout(s).values()))
        q = q - q.mean(0)
        q = q / max(np.linalg.norm(q, axis=1).max(), 1e-9) * r if len(c) > 1 else q
        r = max(r, 0.8)
        for k in range(20000):  # first free place on a spiral
            th = k * 2.399963
            x = 0.35 * np.sqrt(k) * np.array([np.cos(th) * 1.5, np.sin(th)])
            if all(np.linalg.norm(x - y) > r + z + 0.5 for y, z in placed):
                break
        placed.append((x, r))
        P[sorted(c)] = q + x
    return P


def field(name, kmin=4):
    """snapshots X, positions P in km and the indices of the training, validation and test snapshots with
    at least kmin devices in alarm; a gap of one day (telecommunication: one hour) separates the
    periods"""
    c = f'{D}/cache_{name}.npz'
    if os.path.exists(c):
        z = np.load(c)
        X, P, day = z['X'], z['P'], int(z['day'])
    else:
        X, P, day = {'L': _traffic, 'B': _traffic if name == 'Bay' else _river, 'E': _river, 'T': _telecom}[name[0]](
            name
        )
        if name[0] != 'T':
            P = (P - P.mean(0)) * [111.3, 111.3 * np.cos(np.radians(P[:, 0].mean()))]
            P = P[:, ::-1].copy()
        np.savez_compressed(c, X=X, P=P, day=day)
    T = len(X)
    t = np.arange(T)
    k = X.sum(1)
    big = k >= kmin
    g = day if name[0] != 'T' else 60
    tr = big & (t < 0.6 * T)
    va = big & (t >= 0.6 * T + g) & (t < 0.7 * T)
    te = big & (t >= 0.7 * T + g)
    return dict(
        name=name,
        X=X.astype('f4'),
        P=P,
        day=day,
        k=k,
        tr=np.where(tr)[0],
        va=np.where(va)[0],
        te=np.where(te)[0],
        N=X.shape[1],
        quiet=np.where((k < kmin) & (t >= 0.7 * T + g))[0],
    )


def groups(P, M, rng, lo=8, hi=20):
    """M neighborhood groups: a receiver near a randomly chosen device measures the 8 to 20 closest devices"""
    N = len(P)
    nn = np.sort(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)), 1)[:, 1]
    c = P[rng.choice(N, M, replace=M > N)] + rng.normal(0, np.median(nn), (M, 2))
    d2 = ((c[:, None] - P[None]) ** 2).sum(-1)
    A = np.zeros((M, N), 'f4')
    sz = rng.integers(lo, hi + 1, M)
    for m in range(M):
        A[m, np.argsort(d2[m], kind='stable')[: sz[m]]] = 1
    return A, c


# ---------------------------------------------------------------- radio: signals with random phases and controlled power, energy receiver
def _bias(s):
    return np.exp(0.5 * (np.log(10) / 10 * s) ** 2)


def meas_fast(x, A, rng, L=512, snr=10.0, s=1.0):
    """measurements with the mean and the variance of the signal model below, used for training
    x [B,N] states, A [M,N] groups, L symbols per slot, snr per device and symbol in dB, s standard
    deviation of the power control error in dB
    """
    a = np.log(10) / 10 * s
    m1, m2 = np.exp(a * a / 2), np.exp(2 * a * a)
    k = x @ A.T
    v0 = 10 ** (-snr / 10)
    S = m1 * k + np.sqrt(k * max(m2 - m1**2, 0)) * rng.standard_normal(k.shape)
    S = np.maximum(S, 0.05 * k)  # sum of received powers
    var = (S**2 - np.where(k > 0, S**2 / np.maximum(k, 1) * m2 / m1**2, 0) + 2 * v0 * S + v0**2) / L
    return ((S + np.sqrt(np.maximum(var, 0)) * rng.standard_normal(k.shape)) / m1).astype('f4')


def meas_wave(x, A, rng, L=512, snr=10.0, s=1.0):
    """measurements simulated symbol by symbol, used for testing: z_l = sum_i sqrt(p_i) exp(j phi_il) +
    n_l; mean energy minus the noise, divided by the mean power"""
    B, M = len(x), len(A)
    out = np.zeros((B, M))
    v0 = 10 ** (-snr / 10)
    a = np.log(10) / 10 * s
    for b in range(B):
        for m in range(M):
            k = int(round(float(x[b] @ A[m])))
            n = (rng.standard_normal(L) + 1j * rng.standard_normal(L)) * np.sqrt(v0 / 2)
            z = (
                n
                if k == 0
                else (np.exp(0.5 * a * rng.standard_normal(k))[:, None] * np.exp(2j * np.pi * rng.random((k, L)))).sum(
                    0
                )
                + n
            )
            out[b, m] = (np.abs(z) ** 2).mean() - v0
    return (out / _bias(s)).astype('f4')
