"""Fig. 1: overview of SWEEPER.  A schematic drawing; the numbers belong to an invented example."""

from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, PathPatch, Rectangle, Ellipse
from matplotlib.path import Path
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

U, V = 716, 266
H = W * V / U
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, U)
ax.set_ylim(0, V)
ax.axis('off')
r = np.random.default_rng(4)
FS, FT = 8, 9


def box(x, y, w, h, c, f, z=1, lw=0.6, rad=5, ls='-'):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={rad}', fc=f, ec=c, lw=lw, zorder=z, ls=ls)
    ax.add_patch(p)
    return p


def head(x, y, n, s, c):
    ax.add_patch(Circle((x + 7, y), 6.2, fc='white', ec=c, lw=1.0, zorder=9))
    ax.text(x + 7, y - 0.4, n, ha='center', va='center', fontsize=FS, fontweight='bold', color=c, zorder=10)
    ax.text(x + 17, y - 0.3, s, ha='left', va='center', fontsize=FT, fontweight='semibold', color=c, zorder=10)


def arrow(a, b, c, rad=0.0, lw=1.4, z=6, ms=8, ls='-', st='-|>', sh=0):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            connectionstyle=f'arc3,rad={rad}',
            arrowstyle=f'{st},head_width=.22,head_length=.42' if st != '-' else '-',
            mutation_scale=ms,
            lw=lw,
            color=c,
            zorder=z,
            ls=ls,
            shrinkA=sh,
            shrinkB=sh,
            joinstyle='miter',
        )
    )


def text(x, y, s, c=INK, fs=FS, ha='center', va='center', z=12, halo=None, **k):
    t = ax.text(x, y, s, color=c, fontsize=fs, ha=ha, va=va, zorder=z, **k)
    (t.set_path_effects([pe.withStroke(linewidth=1.8, foreground=halo)]) if halo else None)
    return t


def ribbon(x0, a0, b0, x1, a1, b1, c0, c1, al=0.55, z=2, n=60):
    """soft band from the segment (x0, a0..b0) to (x1, a1..b1) with a running colour"""
    u = np.linspace(0, 1, n)
    s = 3 * u**2 - 2 * u**3
    x = x0 + (x1 - x0) * u
    lo, hi = a0 + (a1 - a0) * s, b0 + (b1 - b0) * s
    A, B = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    for i in range(n - 1):
        ax.fill(
            [x[i], x[i + 1] + 0.15, x[i + 1] + 0.15, x[i]],
            [lo[i], lo[i + 1], hi[i + 1], hi[i]],
            fc=A + (B - A) * u[i],
            ec='none',
            alpha=al,
            zorder=z,
        )


NUM = ['#6E757C', '#23508E', '#23805E', '#B3312C', '#8A5A9E', '#8F5F0C', '#1F7A8C', '#22262B', '#5A6068']


def tile(x, y, n, s=13, z=8, c=None):
    c = c or NUM[min(int(n), 8)]
    ax.add_patch(
        FancyBboxPatch(
            (x - s / 2 + 0.7, y - s / 2 - 0.8),
            s,
            s,
            boxstyle='round,pad=0,rounding_size=2.4',
            fc='#8A7A5C',
            ec='none',
            alpha=0.25,
            zorder=z - 0.1,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x - s / 2, y - s / 2), s, s, boxstyle='round,pad=0,rounding_size=2.4', fc='#FFFDF8', ec=c, lw=1.0, zorder=z
        )
    )
    text(x, y - 0.3, str(n), c, FT, fontweight='bold', z=z + 0.1)


# ------------------------------------------------------------------ 1  deliberate collisions
X0, Y0, WA, HA = 4, 53, 147, 209
box(X0, Y0, WA, HA, '#C9BA97', PAPER)
head(X0 + 5, Y0 + HA - 12, '1', 'Deliberate collisions', INK)
t = np.linspace(0, 1, 26)
road = [  # drawn on a frame of its own, then scaled as a whole into the panel
    np.c_[18 + 118 * t, 226 + 22 * np.sin(4 * t)],
    np.c_[30 + 92 * t, 110 + 95 * t + 10 * np.sin(7 * t)],
    np.c_[128 - 60 * t**1.3, 92 + 150 * t],
    np.c_[16 + 120 * t, 128 - 26 * t + 8 * np.sin(6 * t)],
]
fy = lambda y: 88 + (y - 92) * 1.19
for q in road:
    q[:, 1] = fy(q[:, 1])
P = np.concatenate([q[2:-1:3] + r.normal(0, 2.2, (len(q[2:-1:3]), 2)) for q in road])
keep = [0]
for i in range(1, len(P)):
    if np.min(np.hypot(*(P[keep] - P[i]).T)) > 7.6:
        keep.append(i)
K = 0.78
put = lambda p: (np.asarray(p, float) - [79, 180.5]) * [K * 1.05, K * 0.80] + [77.5, 181]
for q in road:
    q = put(q)
    ax.plot(q[:, 0], q[:, 1], color='#E7DCC3', lw=4.6, zorder=1.2, solid_capstyle='round')
    ax.plot(q[:, 0], q[:, 1], color='white', lw=2.2, zorder=1.3)
P = P[keep]
hot = np.hypot((P[:, 0] - 80) / 36, (P[:, 1] - 180) / 36) < 1
hot |= np.hypot(P[:, 0] - 116, P[:, 1] - 116) < 15
hot &= np.arange(len(P)) % 3 != 1
gc = [NAVY, GREEN, OCHRE, PLUM, '#1F7A8C']
mem = []
q5 = np.random.default_rng(11)
near = lambda i: [j for j in range(i) if np.hypot(*(P[i] - P[j])) < 17]
load = np.zeros(5)  # every device has two of the five slots, which differ from those of its neighbors
for i in range(len(P)):
    bad = {g for j in near(i) for g in mem[j]}
    c5 = sorted(range(5), key=lambda g: (g in bad, load[g] + 0.9 * q5.random()))
    mem.append((c5[0], c5[1]))
    load[c5[0]] += 1
    load[c5[1]] += 1
cnt = [sum(1 for m, h in zip(mem, hot) if h and j in m) for j in range(5)]
for (x, y), h, m in zip(put(P), hot, mem):
    if h:
        for k, a in ((5.6, 0.13), (7.6, 0.08)):
            ax.add_patch(Circle((x, y), k, fc=RED, ec='none', alpha=a, zorder=3.4))
        ax.add_patch(Circle((x, y), 5.4, fc='none', ec=RED, lw=1.05, zorder=3.6))
    for j, a0 in zip(m, (90, 270)):
        ax.add_patch(
            mpl.patches.Wedge((x, y), 3.5, a0, a0 + 180, fc=tint(gc[j], 0.95 if h else 0.55), ec='none', zorder=4)
        )
    ax.add_patch(Circle((x, y), 3.5, fc='none', ec='white', lw=0.5, zorder=4.1))
xt, yt = 128, 232
ax.plot([xt - 4.5, xt, xt + 4.5], [yt - 13, yt + 1, yt - 13], color=INK, lw=1.0, zorder=5)
ax.plot([xt - 2.7, xt + 2.7], [yt - 7.5] * 2, color=INK, lw=0.8, zorder=5)
[
    ax.add_patch(mpl.patches.Arc((xt, yt + 1), 2 * k, 2 * k, theta1=20, theta2=160, color=INK, lw=0.8, zorder=5))
    for k in (4.5, 8.0)
]
ax.add_patch(Circle((xt, yt + 1), 1.4, fc=INK, ec='none', zorder=6))
for j in range(5):
    x = X0 + 19 + 27.2 * j
    tile(x, 114, cnt[j], 15, 8, gc[j])
text(X0 + 8, 98.5, 'counts in slots 1 to 5', SUB, FS, 'left')
ax.add_patch(Circle((X0 + 13, 85.4), 4.6, fc='none', ec=RED, lw=1.05, zorder=12))
[
    ax.add_patch(mpl.patches.Wedge((X0 + 13, 85.4), 3.0, a0, a0 + 180, fc=tint(c, 0.95), ec='none', zorder=12))
    for c, a0 in ((NAVY, 90), (OCHRE, 270))
]
text(X0 + 21, 85, 'in alarm', INK, FS, 'left')
[
    ax.add_patch(mpl.patches.Wedge((X0 + 74, 85.4), 3.2, a0, a0 + 180, fc=tint(c, 0.55), ec='none', zorder=12))
    for c, a0 in ((GREEN, 90), (PLUM, 270))
]
text(X0 + 80, 85, 'silent', INK, FS, 'left')
text(X0 + 8, 73, 'colors: slots of a device,', SUB, FS, 'left')
text(X0 + 8, 62.5, 'assigned at random', SUB, FS, 'left')

# ------------------------------------------------------------------ 2  counting
X1, WB = 163, 112
box(X1, Y0, WB, HA, '#A9BDD8', '#F7FAFD')
head(X1 + 5, Y0 + HA - 12, '2', 'Counting', NAVY)
u = np.linspace(0, 1, 160)
ph = r.random(6) * 6.28
wc = [RED, '#C9604C', '#D98C5F', '#E3B06E']
mixw = 0
for k in range(4):
    w = np.sin(2 * np.pi * (3.2 * u) + ph[k] + 1.1 * np.sin(2 * np.pi * u * (1.1 + 0.4 * k) + ph[k + 1]))
    mixw = mixw + w
    ax.plot(X1 + 9 + 40 * u, 232 - 10 * k + 3.7 * w, color=wc[k], lw=1.05, zorder=5)
S = (X1 + 60.5, 217)
ax.add_patch(Circle(S, 7.2, fc='white', ec=NAVY, lw=1.1, zorder=7))
text(*S, '+', NAVY, 10, fontweight='bold', va='center')
for k in range(4):
    ax.plot(
        [X1 + 49, S[0] - 6.8],
        [
            232
            - 10 * k
            + 3.7 * np.sin(2 * np.pi * 3.2 + ph[k] + 1.1 * np.sin(2 * np.pi * (1.1 + 0.4 * k) + ph[k + 1])),
            S[1] + (1.5 - k) * 2.2,
        ],
        color=wc[k],
        lw=1.0,
        zorder=5,
    )
ax.plot(X1 + 72 + 33 * u, 217 + 2.7 * mixw, color=NAVY, lw=1.0, zorder=5)
ax.fill_between(
    X1 + 72 + 33 * u, 217 - 2.5 * np.abs(mixw), 217 + 2.5 * np.abs(mixw), color=SEA(0.35), alpha=0.35, lw=0, zorder=4
)
text(X1 + 8, 188.5, 'random phases:', SUB, FS, 'left')
text(X1 + 8, 178.5, 'energy adds up', SUB, FS, 'left')
bx, by, bw, bh = X1 + 10, 97, 92, 58
v = np.linspace(-0.6, 9.6, 400)
top = 0
for c in range(9):
    sd = np.sqrt(0.012 + 0.06 * c + 0.012 * c * c)
    g = np.exp(-0.5 * ((v - c) / sd) ** 2) / np.sqrt(sd)
    g = g / 3.05 * bh * 0.98
    F = F if c else {}
    F[c] = lambda y, s=sd, m=c: np.exp(-0.5 * ((y - m) / s) ** 2) / np.sqrt(s) / 3.05 * bh * 0.98
    xx = bx + (v + 0.6) / 10.2 * bw
    q = g > 0.25
    col = SEA(0.25 + 0.085 * c)
    ax.fill_between(xx[q], by, by + g[q], color=col, alpha=0.33, lw=0, zorder=4 + 0.01 * c)
    ax.plot(xx[q], by + g[q], color=col, lw=0.95, zorder=4.2 + 0.01 * c)
ax.plot([bx, bx + bw + 2], [by, by], color=INK, lw=0.7, zorder=6)
for c in range(9):
    text(
        bx + (c + 0.6) / 10.2 * bw + (-1.6 if c == 4 else 0.6 if c == 5 else 0),
        by + F[c](c) + 5.6,
        str(c),
        SEA(0.95),
        FS,
        z=13,
        halo='#F7FAFD',
    )
rx = bx + (4.4 + 0.6) / 10.2 * bw
ax.plot([rx, rx], [by, by + 47], color=RED, lw=1.3, zorder=8)
ax.add_patch(Polygon([[rx - 3.2, by + 52], [rx + 3.2, by + 52], [rx, by + 46]], fc=RED, ec='none', zorder=8))
text(rx + 5, by + 59, 'measured $y$', RED, FS, halo='#F7FAFD')
for c in range(3, 7):
    ax.add_patch(Circle((rx, by + F[c](4.4)), 1.7, fc='white', ec=NAVY, lw=1.0, zorder=8.5))
text(X1 + WB / 2, by - 8, 'energy', INK, FS)
ax.add_patch(Circle((X1 + 17, 73.4), 1.9, fc='white', ec=NAVY, lw=1.0, zorder=8.5))
text(X1 + 23, 73.8, 'likelihood $g(c)$', NAVY, FT, 'left', fontweight='semibold')
text(X1 + WB / 2, 60.5, 'of each count $c$', SUB, FS)
ribbon(X0 + WA + 1, 130, 222, X1 - 1, 148, 206, '#E9D9B5', '#C9D8EA', 0.75)

# ------------------------------------------------------------------ 3 and 4  count inference and learned prior
X2, WC = 289, 262
for k in (3, 2, 1):
    box(X2 + 2.6 * k, Y0 - 1.9 * k + 5, WC - 6, HA - 5, '#C9BFA9', '#FFFEFB', z=0.6 - 0.1 * k, lw=0.5)
box(X2, Y0 + 5, WC - 6, HA - 5, '#B5A98C', '#FFFFFF', z=1, lw=0.6)
XR = X2 + WC - 6
ym = 148
nd = 17
dx = np.linspace(X2 + 72, XR - 13, nd)
ax.add_patch(
    FancyBboxPatch(
        (X2 + 3, ym + 10),
        WC - 12,
        Y0 + HA - ym - 13,
        boxstyle='round,pad=0,rounding_size=5',
        fc=MIST,
        ec='none',
        alpha=0.75,
        zorder=1.1,
    )
)
ax.add_patch(
    FancyBboxPatch(
        (X2 + 3, Y0 + 7),
        WC - 12,
        ym - Y0 - 17,
        boxstyle='round,pad=0,rounding_size=5',
        fc=ROSE,
        ec='none',
        alpha=0.75,
        zorder=1.1,
    )
)
head(X2 + 5, Y0 + HA - 12, '3', 'Count inference', NAVY)
text(XR - 7, Y0 + HA - 12.3, 'repeated in rounds', SUB, FS, 'right')
bel = np.array([0.06, 0.1, 0.22, 0.75, 0.93, 0.97, 0.9, 0.55, 0.3, 0.12, 0.06, 0.62, 0.46, 0.2, 0.07, 0.05, 0.04])
G = [(0, 4), (2, 8), (6, 11), (9, 14), (12, 17)]
tx = [dx[a:b].mean() for a, b in G]
tn = [2, 4, 2, 1, 1]
ty = 218
for (a, b), x, n in zip(G, tx, tn):
    for j in range(a, b):
        s = bel[j]
        pth = Path([(x, ty - 6), (x, ty - 27), (dx[j], ym + 32), (dx[j], ym + 6)], [1, 4, 4, 4])
        ax.add_patch(PathPatch(pth, fc='none', ec=SEA(0.42 + 0.5 * s), lw=0.7 + 1.5 * s, alpha=0.9, zorder=3))
    tile(x, ty, n, 13, 7, NAVY)
for (a, b), x, j, f in ((G[0], tx[0], 1, 0.5), (G[2], tx[2], 8, 0.52), (G[4], tx[4], 14, 0.5)):
    ax.add_patch(Circle((x + (dx[j] - x) * f * 0.9, ym + 35), 5.2, fc='white', ec=NAVY, lw=0.8, zorder=6.6))
    text(x + (dx[j] - x) * f * 0.9, ym + 35, '$w$', NAVY, FS)
# recursions of one group
lx, ly, cw, ch, D = X2 + 12, ym + 19, 9.6, 7.4, 5
ax.add_patch(
    FancyBboxPatch(
        (lx - 5, ly - 5), 51.5, 60, boxstyle='round,pad=0,rounding_size=4', fc='white', ec=NAVY, lw=0.8, zorder=5
    )
)
ax.add_patch(
    Polygon(
        [[lx + 46.5, ly + 54], [lx + 46.5, ly + 22], [tx[0] - 6.5, ty - 6]],
        fc=SEA(0.25),
        ec='none',
        alpha=0.35,
        zorder=2.5,
    )
)
path = [0, 0, 1, 1, 2]
for j in range(D - 1):
    for c in range(j + 1):
        for s in (0, 1):
            on = path[j] == c and path[j + 1] == c + s
            ax.plot(
                [lx + j * cw, lx + (j + 1) * cw],
                [ly + c * ch * 1.18, ly + (c + s) * ch * 1.18],
                color=NAVY if on else '#B8C8DC',
                lw=1.9 if on else 0.75,
                zorder=6 if on else 5.5,
            )
for j in range(D):
    for c in range(j + 1):
        on = path[j] == c
        ax.add_patch(
            Circle(
                (lx + j * cw, ly + c * ch * 1.18),
                2.5 if on else 1.9,
                fc=NAVY if on else 'white',
                ec=NAVY if on else '#8FA9CB',
                lw=0.7,
                zorder=6.5,
            )
        )
arrow((lx + 9, ly + 49), (lx + 27, ly + 49), NAVY, lw=1, ms=6, z=7)
arrow((lx + 27, ly + 38.5), (lx + 9, ly + 38.5), OCHRE, lw=1, ms=6, z=7)
text(lx + 1.5, ly + 49.5, r'$\alpha$', NAVY, FT)
text(lx + 1.5, ly + 39, r'$\beta$', '#8F5F0C', FT)
# devices
ax.add_patch(
    FancyBboxPatch(
        (dx[0] - 7, ym - 6.6),
        dx[-1] - dx[0] + 14,
        13.2,
        boxstyle='round,pad=0,rounding_size=6.6',
        fc='white',
        ec='#A79B80',
        lw=0.7,
        zorder=4,
    )
)
for x, b in zip(dx, bel):
    ax.add_patch(Circle((x, ym), 4.3, fc=BEL(b), ec='white', lw=0.6, zorder=6))
    ax.add_patch(Circle((x, ym), 4.3, fc='none', ec='#7C6A55', lw=0.45, zorder=6.1))
text(X2 + 8, ym, 'beliefs $b$', INK, FT, 'left', fontweight='semibold')
# learned prior between the devices
pairs = [
    (3, 5, 1.0),
    (4, 6, 0.9),
    (5, 7, 0.8),
    (3, 7, 0.55),
    (2, 4, 0.5),
    (6, 12, 0.75),
    (7, 11, 0.6),
    (11, 12, 0.9),
    (11, 13, 0.5),
    (5, 12, 0.4),
    (0, 2, 0.3),
    (1, 9, 0.25),
    (8, 10, 0.35),
    (13, 16, 0.3),
    (9, 14, 0.28),
    (4, 15, 0.2),
]
for a, b, s in pairs:
    d = dx[b] - dx[a]
    q = Path(
        [(dx[a], ym - 6), (dx[a], ym - 6 - 0.155 * d - 6), (dx[b], ym - 6 - 0.155 * d - 6), (dx[b], ym - 6)],
        [1, 4, 4, 4],
    )
    ax.add_patch(PathPatch(q, fc='none', ec=HEAT(0.3 + 0.55 * s), lw=0.6 + 1.6 * s, alpha=0.9, zorder=3 + s))
head(X2 + 5, Y0 + 12.3, '4', 'Learned prior', RED)
text(XR - 7, Y0 + 12, 'from past alarms', SUB, FS, 'right')
# its three terms: pairwise matrix, fully connected network, overlapping groups
yb, bs = 85.5, 33
fr = lambda x, c=RED: ax.add_patch(
    FancyBboxPatch((x, yb), bs, bs, boxstyle='round,pad=0,rounding_size=4', fc='white', ec=c, lw=0.8, zorder=4.2)
)
m = 10
hx, hs = X2 + 11, bs / 10
T = np.exp(-np.abs(np.subtract.outer(np.arange(m), np.arange(m))) / 1.7) * r.uniform(0.45, 1, (m, m))
T[2:5, 6:9] = r.uniform(0.4, 0.8, (3, 3))
T[6:9, 2:5] = T[2:5, 6:9].T
np.fill_diagonal(T, 0)
for i in range(m):
    for j in range(m):
        ax.add_patch(
            Rectangle(
                (hx + j * hs, yb + (m - 1 - i) * hs),
                hs,
                hs,
                fc=HEAT(0.04 + 0.8 * T[i, j]),
                ec='white',
                lw=0.25,
                zorder=5,
            )
        )
ax.add_patch(Rectangle((hx, yb), bs, bs, fc='none', ec=RED, lw=0.8, zorder=5.2))
d0 = X2 + 58
fr(d0)
N_ = [
    np.array([(d0 + x, yb + bs / 2 + (k - (n - 1) / 2) * 5.5) for k in range(n)]) for x, n in ((5, 6), (17, 4), (29, 6))
]
for A_, B_ in zip(N_[:-1], N_[1:]):
    ax.add_collection(
        LineCollection(
            [(a, b) for a in A_ for b in B_],
            colors=[HEAT(q) for q in r.uniform(0.25, 0.75, len(A_) * len(B_))],
            lw=0.5,
            zorder=4.5,
        )
    )
for A_ in N_:
    [ax.add_patch(Circle(a, 2.0, fc='white', ec=RED, lw=0.8, zorder=5.5)) for a in A_]
r0 = X2 + 107
fr(r0)
Q_ = 0.895
L_, R_ = (r0 + 13.5 * Q_, yb + 21.5 * Q_), (r0 + 24.5 * Q_, yb + 16 * Q_)
for (x, y), c in ((L_, OCHRE), (R_, NAVY)):
    ax.add_patch(Circle((x, y), 11 * Q_, fc=c, ec='none', alpha=0.13, zorder=4.4))
    ax.add_patch(Circle((x, y), 11 * Q_, fc='none', ec=c, lw=0.9, zorder=4.6))
for x, y, b in ((8, 26, 0.1), (8, 17, 0.9), (18, 21.5, 0.97), (20.5, 15, 0.8), (30, 19.5, 0.15), (28.5, 10.5, 0.1)):
    ax.add_patch(Circle((r0 + x * Q_, yb + y * Q_), 1.9, fc=BEL(b), ec='#7C6A55', lw=0.45, zorder=5))
arrow((r0 + 12.5, yb + 31), (r0 + 26.5, yb + 26.3), RED, lw=1.1, ms=5, rad=-0.3, z=5.6)
arrow((r0 + 21.5, yb + 2.7), (r0 + 7.5, yb + 7.4), RED, lw=1.1, ms=5, rad=-0.3, z=5.6)
for x, l in ((hx, 'pairs'), (d0, 'patterns'), (r0, 'groups')):
    text(x + bs / 2, yb - 5.6, l, INK, FS)
for x in (X2 + 51.5, X2 + 99.5):
    text(x, yb + bs / 2, '+', RED, 10, fontweight='bold')
arrow((X2 + 14, ym - 8), (X2 + 14, yb + bs + 2), NAVY, lw=1.4)
text(X2 + 19, 128.5, 'evidence $e$', NAVY, FS, 'left', halo='#FBF3F0')
ax.add_patch(
    FancyBboxPatch(
        (X2 + 160, yb + 2), 83, 30, boxstyle='round,pad=0,rounding_size=4', fc='white', ec=RED, lw=0.8, zorder=6
    )
)
text(X2 + 201.5, yb + 24.3, 'new prior', INK, FS, z=13)
text(X2 + 201.5, yb + 10.8, r'$a=\pi+\rho(e,b,y)$', RED, FS, z=13)
arrow((X2 + 143, yb + bs / 2), (X2 + 159.5, yb + bs / 2), RED, lw=1.5)
ax.add_patch(
    PathPatch(
        Path(
            [
                (X2 + 243, yb + bs / 2),
                (XR - 5, yb + bs / 2),
                (XR - 5, yb + bs / 2 + 12),
                (XR - 5, ym + 48),
                (XR - 5, ty - 4),
                (XR - 14, ty - 4),
            ],
            [1, 3, 3, 2, 3, 3],
        ),
        fc='none',
        ec=RED,
        lw=1.5,
        zorder=6,
    )
)
arrow((XR - 13, ty - 4), (tx[-1] + 7.5, ty - 4), RED, lw=1.5, z=6)
ribbon(X1 + WB + 1, 124, 186, X2 - 1, 180, 242, '#C9D8EA', '#C9D8EA', 0.75)
text((X1 + WB + X2) / 2 + 0.5, 173, '$g$', NAVY, 10, z=13, fontweight='semibold')

# ------------------------------------------------------------------ 5  beliefs and individual queries
X3 = 566
WD = 146
box(X3, Y0, WD, HA, '#D6BC8A', '#FFFCF5')
head(X3 + 5, Y0 + HA - 12, '5', 'Individual queries', '#8F5F0C')
nr = 7
sx, sy, sw, sh = X3 + 22, 184, 6.75, 6.5
L = np.log(bel / (1 - bel))
fin = np.where(np.arange(nd) == 12, -0.1, np.where(bel > 0.5, 3.2, -3.2))
L0 = np.full(nd, -1.1) + 0.5 * np.sin(np.arange(nd))
for k in range(nr):
    z = L0 + (fin - L0) * (k / (nr - 1)) ** 0.8 + r.normal(0, 0.35 * (1 - k / nr), nd) * (np.arange(nd) != 12)
    for j in range(nd):
        ax.add_patch(
            Rectangle(
                (sx + j * sw, sy + (nr - 1 - k) * sh),
                sw - 0.5,
                sh - 0.8,
                fc=BEL(1 / (1 + np.exp(-z[j]))),
                ec='none',
                zorder=5,
            )
        )
    text(sx - 9, sy + (nr - 1 - k) * sh + sh / 2 - 0.7, str(k + 1), SUB, FS) if k in (0, nr - 1) else None
arrow((sx - 9, sy + (nr - 1) * sh - 4), (sx - 9, sy + sh + 3), SUB, lw=0.7, ms=5)
jx = sx + 12 * sw + sw / 2 - 0.25
ax.add_patch(Rectangle((sx + 12 * sw - 0.8, sy - 0.9), sw + 1.1, nr * sh + 0.9, fc='none', ec=INK, lw=1.0, zorder=7))
text(sx + 8.5 * sw, sy + nr * sh + 6.3, 'belief after each step', INK, FS)
qx, qy = X3 + 103, 155.5
ax.add_patch(Circle((qx, qy), 10.5, fc='white', ec=OCHRE, lw=1.1, zorder=6))
ax.add_patch(Circle((qx, qy), 6.9, fc=BEL(0.45), ec='#7C6A55', lw=0.6, zorder=7))
text(qx, qy - 0.4, '?', INK, 10, fontweight='bold')
for k in (13.5, 16.5):
    ax.add_patch(Circle((qx, qy), k, fc='none', ec=OCHRE, lw=0.7, alpha=0.9 - 0.03 * k, zorder=5))
arrow((jx, sy - 2), (qx + 3, qy + 11.5), INK, lw=1.1, ms=7, rad=-0.1)
text(X3 + 9, 166, 'least certain', INK, FS, 'left')
text(X3 + 9, 155.5, 'device', INK, FS, 'left')
ax.add_patch(
    FancyBboxPatch(
        (X3 + 8, 109.5), 130, 23.5, boxstyle='round,pad=0,rounding_size=4', fc='white', ec=OCHRE, lw=0.8, zorder=5
    )
)
text(X3 + 73, 126.7, 'its reply is added as a', INK, FS)
text(X3 + 73, 116, 'group of one', INK, FS)
arrow((qx, qy - 16.5), (qx, 133), OCHRE, lw=1.2)
# least certain device
gx, gy, gw = X3 + 10, 79.5, 126
u = np.linspace(0, 1, 90)
for i in range(89):
    ax.add_patch(Rectangle((gx + gw * u[i], gy), gw / 88, 7, fc=BEL(u[i]), ec='none', zorder=5))
e = -(u + 1e-9) * np.log2(u + 1e-9) - (1 - u + 1e-9) * np.log2(1 - u + 1e-9)
ax.fill_between(gx + gw * u, gy + 9, gy + 9 + 15 * e, color=OCHRE, alpha=0.22, lw=0, zorder=4)
ax.plot(gx + gw * u, gy + 9 + 15 * e, color=OCHRE, lw=1.1, zorder=5)
text(gx + gw / 2, gy + 15.5, 'uncertainty', '#8F5F0C', FS)
text(gx, gy - 7, 'no alarm', INK, FS, 'left')
text(gx + gw, gy - 7, 'in alarm', INK, FS, 'right')
text(X3 + WD / 2, 60.5, 'query where it is highest', SUB, FS)
ribbon(XR + 9, 136, 162, X3 - 1, 188, 226, '#F3DFC4', '#F3DFC4', 0.9)
# the reply returns to count inference as a group of one device
qt = (XR - 15, 235.3)
ax.add_patch(
    PathPatch(
        Path([(X3 + 8, 121), (X3 - 5.5, 121), (X3 - 5.5, qt[1]), (qt[0] + 12, qt[1])], [1, 2, 2, 2]),
        fc='none',
        ec=OCHRE,
        lw=1.4,
        zorder=8,
        ls=(0, (3, 1.3)),
    )
)
arrow((qt[0] + 13, qt[1]), (qt[0] + 6.5, qt[1]), OCHRE, lw=1.4, z=8, ms=7)
tile(*qt, '?', 11.5, 8, OCHRE)
ax.add_patch(
    PathPatch(
        Path([(qt[0] - 5.5, qt[1]), (qt[0] - 52, qt[1] + 3), (dx[12] + 4, ym + 54), (dx[12], ym + 6)], [1, 4, 4, 4]),
        fc='none',
        ec=OCHRE,
        lw=1.4,
        zorder=6.5,
        ls=(0, (3, 1.3)),
    )
)

# ------------------------------------------------------------------ training
YB, HB = 4, 40
box(4, YB, 708, HB, '#B4CABB', '#F5FAF6')
text(13, YB + 26.7, 'Training on', GREEN, FT, 'left', fontweight='semibold')
text(13, YB + 13.5, 'past alarms', GREEN, FT, 'left', fontweight='semibold')


def mini(x, y, sel, w=43, h=29, cut=None):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0,rounding_size=2.5', fc='white', ec='#9DB8A6', lw=0.7, zorder=3
        )
    )
    Q = (P - P.min(0)) / np.ptp(P, 0) * [w - 9, h - 9] + [x + 4.5, y + 4.5]
    for q, s in zip(Q, sel):
        ax.add_patch(Circle(q, 1.55 if s else 1.2, fc=RED if s else '#B4BCC4', ec='none', zorder=4))
    return Q


A1 = np.hypot(P[:, 0] - 40, P[:, 1] - 255) < 42
A2 = np.hypot(P[:, 0] - 112, P[:, 1] - 120) < 40
ym_ = YB + 5.5
mini(101, ym_, A1)
mini(148, ym_, A2)
arrow((192, YB + 20), (205, YB + 20), GREEN, lw=1.4)
Q = mini(207, ym_, np.where(P[:, 0] - 0.3 * (P[:, 1] - 175) < 82, A1, A2))
ax.plot([207 + 25, 207 + 15], [ym_ + 1.5, ym_ + 27.5], color=GREEN, lw=1.2, ls=(0, (2.5, 1.4)), zorder=5)
text(253, YB + 26.3, 'combine two', INK, FS, 'left')
text(253, YB + 13.5, 'past events', INK, FS, 'left')
arrow((322.5, YB + 20), (333, YB + 20), GREEN, lw=1.4)
vx = np.linspace(0, 1, 90)
for k in range(5):
    g = np.exp(-0.5 * ((vx - 0.1 - 0.19 * k) / (0.025 + 0.016 * k)) ** 2) / (1 + 0.45 * k)
    ax.fill_between(334 + 38 * vx, ym_ + 2, ym_ + 2 + 25 * g, color=SEA(0.3 + 0.12 * k), alpha=0.45, lw=0, zorder=4)
    ax.plot(334 + 38 * vx, ym_ + 2 + 25 * g, color=SEA(0.4 + 0.12 * k), lw=0.8, zorder=4.1)
text(376, YB + 26.3, 'simulate the', INK, FS, 'left')
text(376, YB + 13.5, 'measurements', INK, FS, 'left')
arrow((458.5, YB + 20), (469, YB + 20), GREEN, lw=1.4)
for k in range(7):
    x = 470 + 15.9 * k
    ax.add_patch(
        FancyBboxPatch(
            (x, ym_ + 8.5),
            11.5,
            19.5,
            boxstyle='round,pad=0,rounding_size=2.5',
            fc='white',
            ec=HEAT(0.45 + 0.07 * k),
            lw=0.9,
            zorder=4,
        )
    )
    ax.add_patch(Rectangle((x + 1.8, ym_ + 19.7), 7.9, 5.6, fc=SEA(0.35), ec='none', zorder=5))
    if k < 6:
        ax.add_patch(Rectangle((x + 1.8, ym_ + 11.7), 7.9, 5.6, fc=HEAT(0.38), ec='none', zorder=5))
        arrow((x + 11.5, ym_ + 18.2), (x + 16.4, ym_ + 18.2), INK, lw=0.8, ms=4)
    ax.plot([x + 5.75, x + 5.75], [ym_ + 8.1, ym_ + 3.2], color=GREEN, lw=1, zorder=4)
ax.plot([475.75, 592], [ym_ + 3.2] * 2, color=GREEN, lw=1, zorder=4)
arrow((584, ym_ + 3.2), (599, ym_ + 3.2), GREEN, lw=1.2, ms=6)
text(602, YB + 26.3, 'loss over all steps', INK, FS, 'left')
text(602, YB + 13.5, r'$\Sigma_r\,\omega_r\,$BCE$(b_r,\,x)$', GREEN, FT, 'left')
if __name__ == '__main__':
    save(fig, 'fig1_overview')
