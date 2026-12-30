"""Fig. 6: slots, time and synchronization with one receiver"""

from figstyle import *

H = 2.72
fig = plt.figure(figsize=(W, H))
DD, DS, DA = (0, (5, 1.1, 1.2, 1.1)), (0, (3.2, 1.2)), (0, (2.2, 1.1))
x = DATA['c_share']
wd, y0, hd = 1.66, 0.22, 1.52
DR = '#7C1C1A'
L = [
    ('S128', RED, '-', 1.9, 'o', 'SWEEPER, 128 symbols'),
    ('S32', DR, DA, 1.5, 'v', 'SWEEPER, 32 symbols'),
    ('poll_energy', '#6E7780', '-', 1.2, None, 'polling, 128 symbols'),
    ('poll_sequence', '#6E7780', DS, 1.2, None, 'polling, known sequence'),
    ('coded_12', NAVY, '-', 1.2, None, 'coded ALOHA, 12 bytes'),
    ('coded_4', '#5E86BC', DS, 1.2, None, 'coded ALOHA, 4 bytes'),
]
for i, (key, l, t, u) in enumerate(
    (
        ('rel', 'a', 'slots per 100 devices', [3, 10, 30, 100]),
        ('rms', 'b', 'time (ms) per 100 devices', [3, 10, 30, 100]),
    )
):
    x1 = 0.32 + i * (wd + 0.40)
    tag(fig, x1 - 0.28, 0.03, l, t)
    a = axes(fig, x1, y0, wd, hd)
    for p, c, ls, lw, m, n in L:
        k = f'e_{key}_{p}'
        if k not in DATA or np.isnan(DATA[k]).all():
            continue
        if key == 'rel' and p in ('coded_4', 'poll_sequence'):
            continue
        a.plot(
            x,
            DATA[k],
            color=c,
            ls=ls,
            lw=lw,
            marker=m,
            ms=3.9,
            mec='white',
            mew=0.4,
            label=n if key == 'rms' else None,
            zorder=dict(S128=7, S32=6).get(p, 3),
        )
    a.set_xscale('log')
    a.set_yscale('log')
    a.set_xticks([1, 3, 10, 30, 80])
    a.set_xticklabels(['1', '3', '10', '30', '80'])
    a.set_yticks(u)
    a.set_yticklabels([str(q) for q in u])
    a.minorticks_off()
    a.set_xlabel('devices in alarm (%)', labelpad=0.5, fontsize=8.3)
    net(a)
    if key == 'rel':
        a.text(1.12, 92, 'polling', fontsize=8, color='#565E66', va='bottom')
        a.text(1.12, 32.5, 'SWEEPER', fontsize=8, color=RED, va='bottom')
        a.text(9.0, 9.2, 'coded ALOHA', fontsize=8, color=NAVY, va='center')
        a.set_ylim(2.6, 130)
h = a.get_legend_handles_labels()
fig.legend(
    h[0],
    h[1],
    loc='lower left',
    bbox_to_anchor=(0.03 / W, 0.008),
    ncols=2,
    fontsize=8,
    handlelength=2.0,
    columnspacing=1.2,
    handletextpad=0.4,
    labelspacing=0.18,
    borderpad=0,
)
# c, d: device-specific sequences when the carrier frequency is not known exactly
w2 = 1.20
for i, (f, l) in enumerate((('LA', 'c'), ('Bavaria', 'd'))):
    x1 = 4.40 + i * (w2 + 0.23)
    tag(fig, x1 - (0.30 if i == 0 else 0.06), 0.03, l, ('LA, F1 score (%)', 'Bavaria')[i])
    a = axes(fig, x1, y0, w2, hd)
    g = lambda F: np.where(np.array(F) == 0, 40.0, F)
    for T, c, ls, m, n in (
        (1792, GREEN, DS, 'D', 'sequences, 1792 symbols'),
        (448, '#5C4A8A', '-', 's', 'sequences, 448 symbols'),
    ):
        q = DATA[f's_{f}_{T}']
        k = q[3] == 8
        a.plot(g(q[0][k]), q[1][k], color=c, ls=ls, marker=m, ms=3.4, mec='white', mew=0.35, lw=1.2, label=n, zorder=4)
    a.plot([40, 20000], [DATA[f's_{f}_ours'][0]] * 2, color=RED, lw=1.9, label='SWEEPER (energy only)', zorder=5)
    a.set_xscale('log')
    a.minorticks_off()
    a.set_xticks([40, 300, 3000, 20000])
    a.set_xticklabels(['0', '0.3', '3', '20'])
    a.set_xlim(30, 27000)
    a.set_ylim(58, 102)
    a.set_yticks([60, 70, 80, 90, 100])
    a.set_yticklabels([]) if i else None
    net(a, 'y')
    a.set_xlabel('frequency offset (kHz)', labelpad=0.5, fontsize=8.3)
    [
        a.plot([z * 1.55, z * 1.95], [58 - 1.1, 58 + 1.1], color='#4A4F55', lw=0.7, clip_on=False, zorder=9)
        for z in (40, 48)
    ]
h = a.get_legend_handles_labels()
fig.legend(
    h[0][::-1],
    h[1][::-1],
    loc='lower left',
    bbox_to_anchor=(4.72 / W, 0.008),
    ncols=1,
    fontsize=8,
    handlelength=1.8,
    handletextpad=0.35,
    labelspacing=0.12,
    borderpad=0,
)
if __name__ == '__main__':
    save(fig, 'fig6_cost')
