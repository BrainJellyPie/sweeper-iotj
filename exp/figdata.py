"""Collects the results that the figures show and writes figs/figdata.npz and figs/example.npz"""

import shutil
import struct

import pandas as pd

from base import *
from fields import D as DATA, _river

I, E, T = (J(f'{ONE}/{f}.json') for f in ('intervals', 'evaluate', 'times'))
D = {}
TWO = ('LA', 'Bavaria')


def shapes(f):
    """polylines or polygon rings of an ESRI shapefile"""
    b = open(f, 'rb').read()
    i = 100
    out = []
    while i < len(b):
        n = struct.unpack('>i', b[i + 4 : i + 8])[0] * 2
        q = b[i + 8 : i + 8 + n]
        i += 8 + n
        if struct.unpack('<i', q[:4])[0] in (3, 5):
            a, c = struct.unpack('<2i', q[36:44])
            s = np.frombuffer(q, '<i4', a, 44)
            p = np.frombuffer(q, '<f8', 2 * c, 44 + 4 * a).reshape(-1, 2)
            out += np.split(p, s[1:])
    return out


# Fig. 2: decoders, size of the event, range of a receiver
own = ['Ours', 'PairBP']
M = own + sorted([k for k in I['clear_mean'] if k not in own], key=lambda k: -I['clear_mean'][k])
D['r_methods'] = np.array(M)
D['r_table'] = np.array([[I[f'clear_{n}']['f1'][k] for n in FIELDS] + [I['clear_mean'][k]] for k in M])
for n in STATIONS:
    s = I[f'clear_{n}']['size']
    D[f'r_size_{n}'] = np.array([s['Ours'], np.max([v for k, v in s.items() if k not in own], 0)], float)
    D[f'r_design_{n}'] = np.array([J(f'{ONE}/cell_{n}_0.json')['Ours']['f1'], I[f'clear_{n}']['f1']['Ours']])
    # Fig. 4(a): F1 score after each step
    D[f'r_step_{n}'] = np.mean([E[f'{n}_{s}']['f1'] for s in (0, 1)], 0)
    D[f'r_bp_{n}'] = np.mean([[E[f'{n}_{s}']['bp']] for s in (0, 1)], 0)
for n in TWO:
    # Fig. 4(b) to (d): removal of one part, F1 score against the number of slots
    full, part = J(f'{ONE}/clear_{n}_0.json')['Ours_0.25']['f1'], J(f'{ONE}/removal_{n}_0.json')
    D[f'm_{n}'] = np.array(
        [[full - part[v]['f1']] for v in ('no learned prior', 'one round', 'equal share', 'no combined events')]
    )
    for fr, a in (('0.1', '10'), ('0.25', '25')):
        v = [J(f)[fr] for f in G(f'weak_{n}_*.json') if fr in J(f)]
        y = np.mean([100 * np.array(d['f1']).mean(1) for d in v], 0)
        D[f'u_{n}_{a}'] = np.array([100 * (v[0]['M'] + np.arange(len(y))) / v[0]['N'], y])
    v = J(f'{ONE}/queries_only_{n}_0.json')
    for r in ('doubt', 'random'):
        y = 100 * np.array(v[r]['f1']).mean(1)
        D[f'u_{n}_{r}'] = np.array([100 * np.arange(len(y)) / v['N'], y])
    # Fig. 5: impairments, short histories
    v = J(f'{ONE}/impaired_{n}_0.json')
    p = {r['cond']: r['f1'] for r in J(f'{ONE}/ising_impaired_{n}_0.json')}
    D[f'i_{n}_c'] = np.array([r['cond'] for r in v])
    D[f'i_{n}'] = np.array(
        [[r['f1']['Ours'], max([f for k, f in r['f1'].items() if k != 'Ours'] + [p[r['cond']]['BP']])] for r in v]
    )
    D[f'i_{n}_p'] = np.array([p[r['cond']]['PairBP'] for r in v])
    v = J(f'{ONE}/history_{n}_0.json')
    for k in ('Ours', 'PairBP', 'GNN', 'BP'):
        D[f'h_{n}_{k}'] = np.array(
            [[3, 10, 30, 100], [v[f'{k}_{s}']['f1'] for s in (0.03, 0.1, 0.3)] + [I[f'clear_{n}']['f1'][k]]]
        )
    # Fig. 6(c), (d): device-specific sequences
    v = J(f'{ONE}/sequences.json')[n]
    D[f's_{n}_ours'] = np.array([I[f'weak_{n}']['f1']['Ours']])
    for L in (448, 1792):
        D[f's_{n}_{L}'] = np.array(
            [[r['F'], 100 * r['f1'], 100 * r['f1_big'], r['delay']] for r in v if r['T'] == L and 'ortho' not in r]
        ).T
# Fig. 6(a), (b): slots and time
D['c_share'] = np.array(T['mean share'])
for key, a in (('slots per 100', 'rel'), ('ms per 100', 'rms')):
    for p, v in T['0.1'][key].items():
        D[f'e_{a}_{p.replace(" ", "_")}'] = np.array(v, float)
# Fig. S1: two snapshots with neighborhood groups, map of Bavaria, one gauge per column from the south-west
# to the north-east
Z = np.load(f'{RUNS}/case.npz')
for n in TWO:
    s = int(Z[n + '_stop'])
    D[f'f2_{n}_stop'] = np.array(s)
    D[f'f2_{n}_p0'], D[f'f2_{n}_p1'] = Z[n + '_p'][0].astype('f8'), Z[n + '_p'][s].astype('f8')
    for k in 'PAyx':
        D[f'f2_{n}_{k}'] = Z[f'{n}_{k}']
sg = lambda z: 1 / (1 + np.exp(-z))
s = int(Z['Bavaria_stop'])
steps = np.unique(np.linspace(0, s, 6).astype(int))[1:]
pi = np.clip(Z['Bavaria_pi'], 0.002, 0.998)
R = sg(Z['Bavaria_rounds'])
A = np.concatenate([[pi] * 2, R, Z['Bavaria_p'][steps], [Z['Bavaria_x']] * 3])
o = np.argsort((Z['Bavaria_P'] * [0.6, 1]).sum(1))
A = A[:, o]
D['f2_strip'] = A[:, A.max(0) > 0.2]
D['f2_nr'], D['f2_steps'] = np.array(len(R)), steps
ll = _river('Bavaria')[1]
km = lambda p: (p - ll.mean(0)[::-1]) * [111.3 * np.cos(np.radians(ll[:, 0].mean())), 111.3]
for nm, f in (('rivers', 'river_bavaria_map.shp'), ('land', 'bavaria_map.shp')):
    L = [km(p) for p in shapes(f'{DATA}/rivers/product/visualization/bavaria/{f}')]
    D[f'f2_{nm}'] = np.concatenate(L).astype('f4')
    D[f'f2_{nm}_n'] = np.array([len(p) for p in L])
# Fig. S2: queries and operating conditions with neighborhood groups
ms = ['LMMSE', 'MLP', 'LDAMP', 'GNN', 'Ours']
D['f4_methods'] = np.array(ms)
full = (
    lambda n, k: np.mean(
        [J(f'{RUNS}/{"ours" if k == "Ours" else "main"}/{n}_25_{s}.json')['res'][k]['f1'] for s in (0, 1)]
    )
    * 100
)
ex = lambda p, k: np.mean([J(f)['res'][k]['f1'] for f in sorted(glob.glob(f'{RUNS}/extra/{p}_[01].json'))]) * 100
for n in STATIONS:
    z = [np.load(f'{RUNS}/queries/queries_{n}_{s}.npz') for s in (0, 1)]
    D[f'f5_{n}_ours'], D[f'f5_{n}_rand'] = (np.mean([v[k].mean(1) for v in z], 0) for k in ('doubt', 'random'))
    for k in ('LDAMP', 'GNN', 'NEBP'):
        D[f'f5_{n}_{k}'] = np.mean([np.array(J(f)[k]['wrong']).mean(1) for f in G(f'asked_{n}_*.json')], 0)
for n in TWO:
    D[f'f4_{n}_err_x'] = np.array([0.0, 1.0, 2.0, 3.0])
    D[f'f4_{n}_err_y'] = np.array(
        [[full(n, k) if e == 1 else ex(f'radio_{n}_err{e}', k) for e in range(4)] for k in ms]
    )
    D[f'f4_{n}_history_x'] = np.array([0.03, 0.1, 0.3, 1.0])
    D[f'f4_{n}_history_y'] = np.array(
        [[ex(f'history_{n}_{h}', k) for h in (0.03, 0.1, 0.3)] + [full(n, k)] for k in ms]
    )
    lost = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    a = [J(f)['rows'] for f in sorted(glob.glob(f'{RUNS}/extra/lost_{n}_*.json'))]
    b = [J(f) for f in G(f'outages_{n}_*.json')]
    D[f'f4_{n}_lost_x'] = np.array(lost)
    D[f'f4_{n}_lost_y'] = np.array(
        [
            (
                np.mean([v[k] for v in b], 0)
                if k in b[0]
                else [
                    100 * np.mean([np.mean([o['res'][k]['f1'] for o in v if o['lost'] == q]) for v in a]) for q in lost
                ]
            )
            for k in ms
        ]
    )
np.savez_compressed(f'{ROOT}/figs/figdata.npz', **D)
shutil.copy(f'{ONE}/example.npz', f'{ROOT}/figs/example.npz')
print(len(D), 'arrays')
