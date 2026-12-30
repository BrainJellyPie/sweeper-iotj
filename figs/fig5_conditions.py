"""Fig. 5: impairments and short histories with one receiver"""

from figstyle import *

H = 2.44
fig = plt.figure(figsize=(W, H))
LB = {
    'nominal': 'none',
    'fading 5 dB': 'Rician fading, $K$ = 5 dB',
    'Rayleigh': 'Rayleigh fading',
    'missed 10%': '10% of replies missed',
    'interferer 20%': 'interferer in 20% of slots',
    'power 3 dB': 'power control error, 3 dB',
    'power 6 dB': 'power control error, 6 dB',
    'snr 0 dB': 'SNR of 0 dB',
}
tag(fig, 0.04, 0.03, 'a', 'F1 score (%) under radio impairments')
xb, wb = 1.52, 1.40
hb = H - 0.36 - 0.40
full = [str(q) for q in DATA['i_LA_c']]
for i, (f, t) in enumerate((('LA', 'Los Angeles'), ('Bavaria', 'Bavaria'))):
    a = axes(fig, xb + i * (wb + 0.14), 0.36, wb, hb)
    Y, Z, c = DATA[f'i_{f}'], DATA[f'i_{f}_p'], [str(q) for q in DATA[f'i_{f}_c']]
    a.set_title(t, fontsize=8.2, loc='left', pad=2)
    for r, k in enumerate(full):
        a.axhspan(r - 0.5, r + 0.5, color=PAPER if r % 2 else 'white', lw=0, zorder=0)
        if k in c:
            j = c.index(k)
            y = Y[j]
            q = r == 0
            a.plot(y[::-1], [r, r], color=tint(RED, 0.35), lw=3.6, zorder=2, solid_capstyle='butt')
            a.plot(
                [y[1]],
                [r],
                ls='',
                marker='s',
                ms=4,
                color=NAVY,
                mec='white',
                mew=0.35,
                zorder=4,
                label='best baseline' if q else None,
            )
            a.plot(
                [Z[j]],
                [r],
                ls='',
                marker='D',
                ms=3.7,
                color='#E0A08F',
                mec='#7C1C1A',
                mew=0.6,
                zorder=4.5,
                label='SWEEPER, Ising prior' if q else None,
            )
            a.plot(
                [y[0]],
                [r],
                ls='',
                marker='o',
                ms=4.8,
                color=RED,
                mec='white',
                mew=0.35,
                zorder=5,
                label='SWEEPER, neural prior' if q else None,
            )
    a.set_ylim(len(full) - 0.5, -0.5)
    a.set_yticks(range(len(full)))
    a.set_yticklabels([LB[k] for k in full] if i == 0 else [], fontsize=8)
    a.tick_params(axis='y', length=0, pad=1.5)
    a.spines['left'].set_visible(False)
    a.set_xlim(42, 98)
    a.set_xticks([50, 60, 70, 80, 90])
    net(a, 'x')
h = fig.axes[0].get_legend_handles_labels()
fig.legend(
    h[0][::-1],
    h[1][::-1],
    loc='lower left',
    bbox_to_anchor=((xb - 0.55) / W, 0.008),
    ncols=3,
    fontsize=8,
    handlelength=0.8,
    columnspacing=0.9,
    handletextpad=0.25,
    borderpad=0,
)
# b, c: length of the history
w = 0.96
x0 = 5.02
for i, (f, l) in enumerate((('LA', 'b'), ('Bavaria', 'c'))):
    if f'h_{f}_Ours' not in DATA:
        continue
    a = axes(fig, x0 + i * (w + 0.14), 0.36, w, H - 0.36 - 0.76)
    tag(fig, x0 + i * (w + 0.14) - (0.30 if i == 0 else 0.05), 0.03, l, 'F1 score (%)' if i == 0 else '')
    a.set_title(('Los Angeles', 'Bavaria')[i], fontsize=8.2, loc='left', pad=2)
    for k, c, ls, m, n, u in (
        ('BP', '#767D85', (0, (2.2, 1.1)), 'X', 'BP', 0),
        ('GNN', '#5E86BC', (0, (4, 1.1)), 'P', 'GNN', 0),
        ('PairBP', '#C98676', '-', 'D', 'SWEEPER, Ising', 0),
        ('Ours', RED, '-', 'o', 'SWEEPER, neural', 1),
    ):
        q = DATA[f'h_{f}_{k}']
        a.plot(
            range(4),
            q[1],
            color=c,
            ls=ls,
            marker=m,
            ms=4.8 if u else 3.8,
            mec='white',
            mew=0.35,
            lw=1.9 if u else 1.2,
            label=n,
            zorder=5 if u else 3,
        )
    a.set_xlim(-0.25, 3.25)
    a.set_xticks(range(4))
    a.set_xticklabels(['3', '10', '30', '100'])
    a.set_ylim(64, 100)
    a.set_yticks([70, 80, 90, 100])
    a.set_yticklabels([]) if i else None
    net(a, 'y')
    a.set_xlabel('past snapshots used (%)' if i == 0 else '', labelpad=0.5, fontsize=8.3, x=1.07)
if f'h_LA_Ours' in DATA:
    h = a.get_legend_handles_labels()
    fig.legend(
        h[0][::-1],
        h[1][::-1],
        loc='lower left',
        bbox_to_anchor=(5.02 / W, 0.008),
        ncols=2,
        fontsize=8,
        handlelength=1.6,
        columnspacing=1.2,
        handletextpad=0.35,
        labelspacing=0.14,
        borderpad=0,
    )
if __name__ == '__main__':
    save(fig, 'fig5_conditions')
