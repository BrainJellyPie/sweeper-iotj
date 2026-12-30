"""Fig. 3: two events collected by one receiver with randomized groups"""

from figstyle import *
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import LineCollection
from scipy.sparse.csgraph import minimum_spanning_tree

EX = np.load(f'{HERE}/example.npz')
Z = lambda n, k: EX[f'{n}_{k}']
NUM = ['#6E757C', '#23508E', '#23805E', '#B3312C', '#8A5A9E', '#8F5F0C', '#1F7A8C', '#5B4636', '#22262B']
rivers, land = [np.split(DATA[f'f2_{k}'], np.cumsum(DATA[f'f2_{k}_n'])[:-1]) for k in ('rivers', 'land')]
H = 2.86
fig = plt.figure(figsize=(W, H))


def ground(ax, n):
    P = Z(n, 'P')
    if n == 'Bavaria':
        [ax.fill(p[:, 0], p[:, 1], fc=PAPER, ec='#C9B88F', lw=0.6, zorder=0) for p in land]
        ax.add_collection(LineCollection(rivers, colors='#BFD0E3', lw=0.35, zorder=0.5))
        xy = np.concatenate(land)
        lo, hi = xy.min(0) - 5, xy.max(0) + 5
    else:
        D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
        T = minimum_spanning_tree(D + 1e-6).tocoo()
        s = [(P[i], P[j]) for i, j, v in zip(T.row, T.col, T.data) if v < 3.5]
        ax.set_facecolor(PAPER)
        ax.add_collection(LineCollection(s, colors='#E6DAC0', lw=3.8, capstyle='round', zorder=0.4))
        ax.add_collection(LineCollection(s, colors='white', lw=2.1, capstyle='round', zorder=0.5))
        lo, hi = P.min(0) - [1.1, 1.2], P.max(0) + [1.1, 1.2]
    b = ax.get_position()
    w, h = b.width * W, b.height * H
    m, c = (lo + hi) / 2
    km = max((hi[0] - lo[0]) / w, (hi[1] - lo[1]) / h) if n != 'LA' else 0
    ax.set_xlim(*((m - km * w / 2, m + km * w / 2) if km else (lo[0], hi[0])))
    ax.set_ylim(*((c - km * h / 2, c + km * h / 2) if km else (lo[1], hi[1])))
    ax.set_xticks([])
    ax.set_yticks([])
    [q.set_visible(False) for q in ax.spines.values()]


def belief(ax, n, p, s=8.5, ring=True):
    ground(ax, n)
    P, x = Z(n, 'P'), Z(n, 'x') > 0
    o = np.argsort(np.where(p > 0.5, p, -np.abs(p - 0.5)))
    bad = (p > 0.5) != x
    hot = p[o] > 0.5
    ax.scatter(*P[o][hot].T, s=s * 3.4, c=RED, alpha=0.10, lw=0, zorder=1)
    ax.scatter(*P[o].T, s=s, c=BEL(p[o]), ec='#7C6A55', lw=0.25, zorder=2)
    if ring:
        ax.scatter(*P[bad].T, s=s * 3.6, fc='none', ec=INK, lw=0.8, zorder=3)
    return int(bad.sum())


def slots(x, y, n, per, w, h=0.135):  # the measured counts in the order of the slots
    c = np.clip(np.round(Z(n, 'y')), 0, 99).astype(int)
    r = int(np.ceil(len(c) / per))
    a = axes(fig, x, y, per * w, r * h)
    a.set_xlim(0, per)
    a.set_ylim(r, 0)
    a.axis('off')
    for i, k in enumerate(c):
        u, v = i % per, i // per
        col = NUM[min(k, 8)]
        a.add_patch(
            FancyBboxPatch(
                (u + 0.06, v + 0.06),
                0.88,
                0.88,
                boxstyle='round,pad=0,rounding_size=.16',
                mutation_aspect=w / h,
                fc='white' if k else '#F3F1EB',
                ec=col,
                lw=0.55,
            )
        )
        a.text(
            u + 0.5,
            v + 0.54,
            str(k),
            ha='center',
            va='center',
            fontsize=8 if k < 10 else 7.4,
            color=col,
            fontweight='semibold',
        )
    return r * h


T0 = 0.165
xB = 2.33
hs = slots(0.04, T0, 'LA', 17, 0.131)
tag(fig, 0.04, 0.015, 'a', f"Los Angeles, counts in {len(Z('LA', 'c'))} slots")
slots(xB, T0, 'Bavaria', 40, (W - 0.03 - xB) / 40)
tag(fig, xB, 0.015, 'd', f"Bavaria, counts in {len(Z('Bavaria', 'c'))} slots")
y1 = T0 + hs + 0.05
hL = (H - 0.19 - y1 - 2 * T0 - 0.03) / 2
wL = 17 * 0.131
for i, (l, p, t) in enumerate((('b', 'bp', 'counts only'), ('c', 'last', 'SWEEPER'))):
    y = y1 + i * (hL + T0 + 0.03)
    a = axes(fig, 0.04, y + T0, wL, hL)
    e = belief(a, 'LA', Z('LA', p))
    tag(fig, 0.04, y + 0.015, l, f'{t}, {e} errors')
hB = H - 0.19 - y1 - T0
wB = (W - 0.03 - xB - 0.10) / 3
for i, (l, p, t) in enumerate((('e', 'x', 'true states'), ('f', 'bp', 'counts only'), ('g', 'last', 'SWEEPER'))):
    X = xB + i * (wB + 0.05)
    a = axes(fig, X, y1 + T0, wB, hB)
    e = belief(a, 'Bavaria', Z('Bavaria', p).astype(float), ring=i > 0)
    tag(
        fig,
        X,
        y1 + 0.015,
        l,
        f"{t}, {int(Z('Bavaria', 'x').sum())} in alarm" if i == 0 else f'{t}, {e} errors',
        size=8.3,
    )
yk = H - 0.085
xk = 3.0
put = lambda x, s, ha='left': fig.text((xk + x) / W, 1 - yk / H, s, fontsize=8, ha=ha, va='center')
put(-0.05, 'estimated probability of an alarm   0', 'right')
c = axes(fig, xk, yk - 0.055, 1.1, 0.11)
c.imshow(np.linspace(0, 1, 256)[None], aspect='auto', cmap=BEL)
c.axis('off')
put(1.15, '1')
put(1.62, 'incorrect state')
q = axes(fig, xk + 1.42, yk - 0.08, 0.16, 0.16)
q.axis('off')
q.scatter([0.5], [0.5], s=30, fc=BEL(0.4), ec=INK, lw=0.8)
q.set_xlim(0, 1)
q.set_ylim(0, 1)
if __name__ == '__main__':
    save(fig, 'fig3_events', lo=7.3)
