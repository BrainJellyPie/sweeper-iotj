"""Fig. 4: contribution of counts and learned prior, and the use of further slots"""

from figstyle import *

H = 2.48
fig = plt.figure(figsize=(W, H))
DOT, DS = (0, (1.2, 1.0)), (0, (3.2, 1.2))
LT = {f: '-' if f in ('LA', 'Bavaria', 'Telecom439') else DS for f in FIELDS}
# a: F1 after each step of count inference
tag(fig, 0.04, 0.03, 'a', 'F1 score (%) after each step')
a = axes(fig, 0.30, 0.24, 1.70, H - 0.24 - 0.80)
for f, t in zip(FIELDS[:4], TITLE):
    y = DATA[f'r_step_{f}']
    a.plot(
        np.arange(1, len(y) + 1),
        y,
        color=FC[f],
        marker=FM[f],
        ms=4,
        mec='white',
        mew=0.4,
        lw=1.5,
        ls=LT[f],
        zorder=4,
        label=t,
        clip_on=False,
    )
    a.plot(
        [7.45, 8.15], [DATA[f'r_bp_{f}'][0]] * 2, color=FC[f], lw=2.2, solid_capstyle='butt', clip_on=False, zorder=4
    )
a.axvspan(7.3, 8.3, color=PAPER, lw=0, zorder=0)
a.text(7.8, 30, 'BP', fontsize=8, ha='center', va='center', color=INK)
a.set_xlim(0.75, 8.3)
a.set_ylim(0, 102)
a.set_yticks([0, 25, 50, 75, 100])
a.set_xticks(range(1, 8))
a.set_xlabel('step of count inference', labelpad=1, fontsize=8.3)
net(a, 'y')
h = a.get_legend_handles_labels()
fig.legend(
    h[0],
    h[1],
    loc='lower left',
    bbox_to_anchor=(0.16 / W, 0.012),
    ncols=2,
    fontsize=8,
    labelspacing=0.14,
    borderpad=0,
    handlelength=1.8,
    columnspacing=0.9,
)
# b: loss of F1 when one part is removed
x2 = 3.00
wr = 1.05
tag(fig, 2.18, 0.03, 'b', 'loss of F1 score (points)')
vs = ['learned\nprior', 'rounds\n2 to 6', 'count\nmessages', 'combined\nevents']
n = len(vs)
x2 = 2.76
wr = 1.28
a = axes(fig, x2, 0.24, wr, H - 0.24 - 0.58)
for i in range(n):
    a.axhspan(i - 0.5, i + 0.5, color=PAPER if i % 2 else 'white', lw=0, zorder=0)
    for f, dy in (('LA', -0.20), ('Bavaria', 0.20)):
        y = DATA[f'm_{f}'][i]
        a.plot([0, y.mean()], [i + dy] * 2, color=tint(FC[f], 0.62), lw=5.6, zorder=3, solid_capstyle='butt')
        a.plot(y, [i + dy] * len(y), ls='', marker=FM[f], ms=3.6, color=FC[f], mec='white', mew=0.35, zorder=4)
a.set_yticks(range(n))
a.set_yticklabels(vs, linespacing=0.95)
a.tick_params(axis='y', length=0, pad=2)
a.axvline(0, color=INK, lw=0.7)
a.set_ylim(n - 0.5, -0.5)
a.set_xlim(-0.6, 13.4)
a.set_xticks([0, 4, 8, 12])
a.spines['left'].set_visible(False)
net(a, 'x')
[
    a.plot([], [], color=tint(FC[f], 0.62), lw=4, marker=FM[f], ms=3.8, mfc=FC[f], mec='white', mew=0.4, label=t)
    for f, t in (('LA', 'Los Angeles'), ('Bavaria', 'Bavaria'))
]
h = a.get_legend_handles_labels()
fig.legend(
    h[0],
    h[1],
    loc='lower left',
    bbox_to_anchor=(2.36 / W, 0.012),
    ncols=2,
    fontsize=8,
    borderpad=0,
    handlelength=1.3,
    columnspacing=0.8,
    handletextpad=0.4,
)
# c, d: what a slot is used for
w = 1.25
for k, (f, l) in enumerate((('LA', 'c'), ('Bavaria', 'd'))):
    x1 = 4.40 + k * (w + 0.19)
    tag(fig, x1 - (0.26 if k == 0 else 0.06), 0.03, l, ('LA, F1 score (%)', 'Bavaria')[k])
    a = axes(fig, x1, 0.24, w, H - 0.24 - 0.80)
    for s, c, ls, lw, nm in (
        ('random', '#94804F', DOT, 1.3, 'queries only, random'),
        ('doubt', NAVY, DS, 1.4, 'queries only, ordered'),
        ('10', '#CF7A6E', '-', 1.5, '10 groups, then queries'),
        ('25', RED, '-', 1.9, '25 groups, then queries'),
    ):
        if f'u_{f}_{s}' not in DATA:
            continue
        x, y = DATA[f'u_{f}_{s}']
        q = x <= 62
        a.plot(x[q], y[q], color=c, ls=ls, lw=lw, label=nm, zorder=5 if c == RED else 3)
        if s in ('10', '25'):
            a.plot(x[:1], y[:1], ls='', marker='o', ms=4.6, color=c, mec='white', mew=0.4, zorder=6)
    a.set_xlim(0, 62)
    a.set_ylim(0, 102)
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_yticklabels([]) if k else None
    a.set_xticks([0, 10, 25, 40, 55])
    net(a, 'y')
    a.set_xlabel('slots per 100 devices', labelpad=1, fontsize=8.3)
h = a.get_legend_handles_labels()
fig.legend(
    h[0][::-1],
    h[1][::-1],
    loc='lower left',
    bbox_to_anchor=(4.02 / W, 0.012),
    ncols=2,
    fontsize=8,
    handlelength=1.5,
    columnspacing=0.7,
    handletextpad=0.35,
    labelspacing=0.14,
    borderpad=0,
)
if __name__ == '__main__':
    save(fig, 'fig4_modules')
