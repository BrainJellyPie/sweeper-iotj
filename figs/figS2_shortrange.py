"""Fig. S2: neighborhood groups: errors against queries, and three operating conditions"""

from figstyle import *

H = 2.60
fig = plt.figure(figsize=(W, H))
DOT, DS = (0, (1.2, 1.0)), (0, (3.2, 1.2))
K = lambda f, s: DATA[f'f5_{f}_{s}']
tag(fig, 0.04, 0.03, 'a', 'errors per snapshot against queries')
w, hh = 1.45, 0.74
for k, f in enumerate(('LA', 'Bay', 'Bavaria', 'EastGermany')):
    a = axes(fig, 0.30 + (k % 2) * (w + 0.28), 0.335 + (k // 2) * (hh + 0.20), w, hh)
    a.set_title(TITLE[k], fontsize=8.2, loc='left', pad=1.5)
    for s, c, ls, nm in (
        ('rand', '#94804F', DOT, 'random order'),
        ('NEBP', '#6A3F80', DS, 'NEBP'),
        ('GNN', COL['GNN'], (0, (4, 1.1)), 'GNN'),
        ('LDAMP', NAVY, '-', 'L-AMP'),
        ('ours', RED, '-', 'SWEEPER'),
    ):
        e = K(f, s)
        u = s == 'ours'
        a.plot(np.arange(len(e)), e, color=c, ls=ls, lw=1.9 if u else 1.15, label=nm, zorder=5 if u else 3)
        a.fill_between(np.arange(len(e)), e, 0, color=c, alpha=0.13, lw=0) if u else None
    a.set_xlim(0, 80)
    a.set_xticks([0, 20, 40, 60, 80])
    net(a, 'y')
    a.set_ylim(0, None)
    a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
    a.set_xticklabels([]) if k < 2 else None
    a.set_xlabel('queries', fontsize=8.3, labelpad=0.5) if k > 1 else None
h = a.get_legend_handles_labels()
fig.legend(
    h[0][::-1],
    h[1][::-1],
    loc='lower left',
    bbox_to_anchor=(0.16 / W, 0.006),
    ncols=5,
    fontsize=8,
    handlelength=1.4,
    columnspacing=0.7,
    handletextpad=0.35,
    borderpad=0,
)
ms = [str(m) for m in DATA['f4_methods']]
x0, w, gap, y0 = 4.06, 0.80, 0.26, 0.335
hh = 0.80
for j, (key, xl, le) in enumerate(
    (('err', 'control error (dB)', 'b'), ('lost', 'outages (%)', 'c'), ('history', 'snapshots (%)', 'd'))
):
    X0 = x0 + j * (w + gap)
    tag(fig, X0 - (0.36 if j == 0 else 0.22), 0.03, le, ('F1 score (%)', '', '')[j])
    for i, f in enumerate(('LA', 'Bavaria')):
        a = axes(fig, X0, y0 + i * (hh + 0.14), w, hh)
        v = DATA[f'f4_{f}_{key}_x']
        Y = DATA[f'f4_{f}_lost2'] if key == 'lost' and f'f4_{f}_lost2' in DATA else DATA[f'f4_{f}_{key}_y']
        x = np.arange(len(v)) if key == 'history' else v * (100 if key == 'lost' else 1)
        lo, hi = Y.min(), Y.max() + 0.01
        for m, y in zip(ms, Y):
            u = m == 'Ours'
            a.plot(
                x,
                y,
                color=COL[m],
                ls=DASH[m],
                marker=MARK[m],
                ms=SIZE[m],
                lw=2 if u else 1.0,
                mec='white',
                mew=0.35,
                zorder=OVER[m],
                label=dict(LDAMP='L-AMP', MLP='D-QGT', GNN='GNN').get(m, NAME[m]),
            )
        a.set_ylim(lo - 0.06 * (hi - lo), hi + 0.10 * (hi - lo))
        net(a, 'y')
        a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
        a.set_xticks(x if key == 'history' else [0, 1, 2, 3] if key == 'err' else [0, 25, 50])
        if key == 'history':
            a.set_xticklabels([f'{100 * q:g}' for q in v])
        a.set_xlabel(xl, labelpad=0.5, fontsize=8.3) if i else a.set_xticklabels([])
        if j == 0:
            a.set_ylabel(('LA', 'Bavaria')[i], labelpad=1.5, fontsize=8.3)
h = a.get_legend_handles_labels()
fig.legend(
    h[0][::-1],
    h[1][::-1],
    loc='lower right',
    bbox_to_anchor=(0.999, 0.006),
    ncols=5,
    fontsize=8,
    handlelength=1.45,
    columnspacing=0.6,
    handletextpad=0.25,
    borderpad=0,
)
if __name__ == '__main__':
    save(fig, 'figS2_shortrange')
