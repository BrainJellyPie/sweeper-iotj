"""Fig. S1: two snapshots with neighborhood groups"""

from figstyle import *
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import LineCollection
from scipy.sparse.csgraph import minimum_spanning_tree

NUM = ['#6E757C', '#23508E', '#23805E', '#B3312C', '#8A5A9E', '#8F5F0C', '#1F7A8C', '#5B4636', '#22262B']
Z = lambda n, k: DATA[f'f2_{n}_{k}']
rivers, land = [np.split(DATA[f'f2_{k}'], np.cumsum(DATA[f'f2_{k}_n'])[:-1]) for k in ('rivers', 'land')]
H = 2.66
fig = plt.figure(figsize=(W, H))
T0 = 0.165


def ground(ax, n):  # roads (links of a spanning tree) or the river map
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
    ax.set_ylim(lo[1], hi[1])
    half = (hi[0] - lo[0]) / 2 if n == 'LA' else (hi[1] - lo[1]) * w / h / 2
    m = (lo[0] + hi[0]) / 2
    ax.set_xlim(m - half, m + half)
    ax.set_xticks([])
    ax.set_yticks([])
    [q.set_visible(False) for q in ax.spines.values()]


def counts(ax, n, s=0.112, s2=0.148):  # measured counts as tiles that do not overlap; a line leads to the group
    ground(ax, n)
    P, A, y = Z(n, 'P').astype(float), Z(n, 'A'), Z(n, 'y')
    ax.scatter(*P.T, s=3, c='#A9B1B9', lw=0, zorder=1)
    home = np.array([P[a > 0].mean(0) for a in A])
    q = home.copy()
    c = np.clip(np.round(y), 0, 99).astype(int)
    (X0, X1), (Y0, Y1) = ax.get_xlim(), ax.get_ylim()
    b = ax.get_position()
    w, h = b.width * W / (X1 - X0), b.height * H / (Y1 - Y0)
    sx, sy = np.where(c > 9, s2, s) / w, s / h
    mx = (sx[:, None] + sx) / 2 + 0.010 / w
    up = np.triu(np.ones(len(q)), 1)[..., None]
    for it in range(9000):
        d = q[:, None] - q[None]
        ox, oy = mx - np.abs(d[..., 0]), sy + 0.010 / h - np.abs(d[..., 1])
        hit = (ox > 0) & (oy > 0) & ~np.eye(len(q), dtype=bool)
        if not hit.any():
            break
        ux = ox * w < oy * h
        sg = np.where(d == 0, 2 * up - 1, np.where(d >= 0, 1.0, -1.0))
        g = np.stack([(hit * ux * sg[..., 0] * ox).sum(1), (hit * ~ux * sg[..., 1] * oy).sum(1)], 1)
        q += (
            0.34 * g
            + np.random.default_rng(it).normal(0, 0.02, q.shape) * np.array([s / w, sy]) * (it < 8000)
            - 0.0006 * (q - home)
        )
        q[:, 0] = q[:, 0].clip(X0 + sx * 0.55, X1 - sx * 0.55)
        q[:, 1] = q[:, 1].clip(Y0 + sy * 0.55, Y1 - sy * 0.55)
    print(
        n,
        'deepest overlap of two tiles: %.4f in'
        % max(0, (np.minimum(ox * w, oy * h)[hit].max() if hit.any() else 0) - 0.010),
    )
    for (a, e), (u, v), k, z in zip(q, home, c, sx):
        col = NUM[min(k, 8)]
        ax.plot([a, u], [e, v], color=col, lw=0.45, alpha=0.6, zorder=2)
        ax.add_patch(
            FancyBboxPatch(
                (a - z / 2, e - sy / 2),
                z,
                sy,
                boxstyle=f'round,pad=0,rounding_size={.022 / w}',
                mutation_aspect=w / h,
                fc='white' if k else '#F3F1EB',
                ec=col,
                lw=0.6,
                zorder=3,
            )
        )
        ax.text(
            a, e - 0.03 * sy, str(k), ha='center', va='center', fontsize=8, color=col, fontweight='semibold', zorder=4
        )


def belief(ax, n, p, s=8.5):
    ground(ax, n)
    P, x = Z(n, 'P'), Z(n, 'x') > 0
    o = np.argsort(np.where(p > 0.5, p, -np.abs(p - 0.5)))
    bad = (p > 0.5) != x
    hot = p[o] > 0.5
    ax.scatter(*P[o][hot].T, s=s * 3.4, c=RED, alpha=0.10, lw=0, zorder=1)
    ax.scatter(*P[o].T, s=s, c=BEL(p[o]), ec='#7C6A55', lw=0.25, zorder=2)
    ax.scatter(*P[bad].T, s=s * 3.6, fc='none', ec=INK, lw=0.8, zorder=3)
    return int(bad.sum())


# left: Los Angeles
hL = (H - 0.025 - 3 * T0 - 2 * 0.02) / 3
wL = hL * 2.02 / 0.815
st = {n: int(Z(n, 'stop')) for n in ('LA', 'Bavaria')}
L = [axes(fig, 0.04, T0 + i * (hL + T0 + 0.02), wL, hL) for i in range(3)]
counts(L[0], 'LA')
w0, w1 = belief(L[1], 'LA', Z('LA', 'p0')), belief(L[2], 'LA', Z('LA', 'p1'))
for i, (s, t) in enumerate(
    (
        ('a', f"Los Angeles, {len(Z('LA', 'A'))} counts"),
        ('b', f'from counts, {w0} errors'),
        ('c', f"{st['LA']} queries, {w1} errors"),
    )
):
    tag(fig, 0.04, 0.015 + i * (hL + T0 + 0.02), s, t)
# right: Bavaria, both directions with the same scale
xB = 0.04 + wL + 0.12
hB = 1.70
ext = np.ptp(np.concatenate(land), axis=0) + 10
wE = hB * ext[0] / ext[1]
wD = W - 0.03 - xB - 2 * wE - 0.06
XB = [xB, xB + wD + 0.03, xB + wD + wE + 0.06]
B = [axes(fig, x, T0, w, hB) for x, w in zip(XB, (wD, wE, wE))]
counts(B[0], 'Bavaria')
v0, v1 = belief(B[1], 'Bavaria', Z('Bavaria', 'p0')), belief(B[2], 'Bavaria', Z('Bavaria', 'p1'))
for x, s, t in zip(
    XB,
    'def',
    (f"Bavaria, {len(Z('Bavaria', 'A'))} counts", f'from counts, {v0} errors', f"{st['Bavaria']} queries, {v1} errors"),
):
    tag(fig, x, 0.015, s, t)
# the same snapshot of Bavaria as a strip, one column for each gauge, from the south-west to the north-east
I = DATA['f2_strip']
nr, ns = int(DATA['f2_nr']), len(DATA['f2_steps'])
y = T0 + hB + 0.025
tag(fig, xB, y, 'g', f'Bavaria, {I.shape[1]} gauges')
a = axes(fig, xB + 0.55, y + 0.165, W - 0.04 - xB - 0.55, H - y - 0.165 - 0.03)
a.imshow(I, aspect='auto', cmap=BEL, vmin=0, vmax=1, interpolation='nearest')
a.set_yticks([0.5, 1.5 + nr / 2, 1.5 + nr + ns / 2, 2.5 + nr + ns])
a.set_yticklabels(['prior', 'rounds', 'queries', 'truth'])
a.tick_params(length=0)
a.set_xticks([])
[a.axhline(v, color='white', lw=1.6) for v in (1.5, 1.5 + nr, 1.5 + nr + ns)]
[s.set_visible(False) for s in a.spines.values()]
xk = W - 1.92
yk = y + 0.075
put = lambda x, s, ha='left': fig.text((xk + x) / W, 1 - yk / H, s, fontsize=8, ha=ha, va='center')
put(-0.04, 'alarm probability  0', 'right')
c = axes(fig, xk, yk - 0.058, 0.90, 0.116)
c.imshow(np.linspace(0, 1, 256)[None], aspect='auto', cmap=BEL)
c.axis('off')
put(0.94, '1')
put(0.45, '0.5', 'center')
put(1.35, 'error')
q = axes(fig, xk + 1.17, yk - 0.08, 0.16, 0.16)
q.axis('off')
q.scatter([0.5], [0.5], s=30, fc=BEL(0.4), ec=INK, lw=0.8)
q.set_xlim(0, 1)
q.set_ylim(0, 1)
if __name__ == '__main__':
    save(fig, 'figS1_neighborhood')
