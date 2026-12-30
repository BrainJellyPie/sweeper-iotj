"""Fig. 2: one receiver with randomized groups: decoders, size of the event, and the number of devices that a
receiver hears"""

from figstyle import *

NAME.update(
    NeuralBP='Neural BP',
    Ours='SWEEPER, neural prior',
    PairBP='SWEEPER, Ising prior',
    MLP='Deep QGT (D-QGT)',
    LDAMP='Learned AMP (L-AMP)',
    NEBP='Neural-enhanced BP (NEBP)',
    BP='Belief propagation (BP)',
)
V0, MS = DATA['r_table'], [str(m) for m in DATA['r_methods']]
V = np.c_[V0[:, :6], V0[:, :4].mean(1), V0[:, 6]]
o = [i for i, m in enumerate(MS) if m in ('Ours', 'PairBP')] + sorted(
    [i for i, m in enumerate(MS) if m not in ('Ours', 'PairBP')], key=lambda i: -V[i, 6]
)
V, MS = V[o], [MS[i] for i in o]
H = 2.64
fig = plt.figure(figsize=(W, H))
n = len(MS)
cm = LSC.from_list('t', ['#FBF9F4', '#F1E7CF', '#E1E7E9', '#C6D4E6', '#A3BBD9'])
# a: decoders
tag(fig, 0.04, 0.03, 'a', 'F1 score (%) of all decoders')
x0, w, y0 = 1.60, 2.62, 0.58
h = min(H - y0 - 0.06, n * 0.232)
a = axes(fig, x0, y0, w, h)
a.set_xlim(0, 8.12)
a.set_ylim(n, 0)
a.axis('off')
lo, hi = V.min(0), V.max(0)
S = np.clip((V - lo) / (hi - lo + 1e-9), 0, 1) ** 1.6
for i in range(n):
    own = MS[i] in ('Ours', 'PairBP')
    for j in range(8):
        x = j + (0.12 if j > 5 else 0)
        best = V[i, j].round(1) >= hi[j].round(1) - 1e-9
        a.add_patch(plt.Rectangle((x + 0.025, i + 0.04), 0.95, 0.92, fc=cm(S[i, j]), lw=0))
        a.text(
            x + 0.5,
            i + 0.53,
            f'{V[i, j]:.1f}',
            ha='center',
            va='center',
            fontsize=8,
            fontweight='bold' if best else 'normal',
            color=INK,
        )
    a.text(-0.08, i + 0.53, NAME[MS[i]], ha='right', va='center', fontsize=8.1, color=RED if own else INK)
for j, s in enumerate(['LA', 'Bay', 'Bav.', 'East', 'T439', 'T474', 'roads,\nrivers', 'all']):
    a.text(j + 0.5 + (0.12 if j > 5 else 0), -0.18, s, ha='center', va='baseline', fontsize=8, linespacing=0.95)
a.plot([-3.55, 8.10], [2.0] * 2, color=SUB, lw=0.6, clip_on=False, zorder=6)
a.plot([6.18, 8.06], [-1.42] * 2, color=SUB, lw=0.6, clip_on=False)
a.text(7.12, -1.46, 'mean', ha='center', va='bottom', fontsize=8)
# b: size of the event
xb, wb, gb = 4.62, 0.66, 0.12
tag(fig, 4.33, 0.03, 'b', 'F1 score (%) by alarms')
hb = 0.74
for i, f in enumerate(('LA', 'Bay', 'Bavaria', 'EastGermany')):
    a = axes(fig, xb + (i % 2) * (wb + gb), 0.34 + (i // 2) * (hb + 0.20), wb, hb)
    a.set_title(('Los Angeles', 'Bay Area', 'Bavaria', 'East Germany')[i], fontsize=8, loc='left', pad=1.5)
    Y = DATA[f'r_size_{f}']
    for y, c, ls, m, l, lw in zip(
        Y[1::-1], (NAVY, RED), ((0, (3.2, 1.2)), '-'), 'so', ('best baseline', 'neural prior'), (1.2, 1.8)
    ):
        a.plot(
            range(4),
            y,
            color=c,
            ls=ls,
            marker=m,
            ms=3.9 if c == RED else 3.2,
            mec='white',
            mew=0.35,
            lw=lw,
            label=l,
            zorder=5 if c == RED else 3,
        )
    a.set_xlim(-0.35, 3.35)
    a.set_ylim(72, 102.5)
    a.set_yticks([80, 90, 100])
    a.set_yticklabels([]) if i % 2 else None
    a.set_xticks(range(4))
    a.set_xticklabels(['4', '8', '20', '60'] if i > 1 else [])
    a.tick_params(axis='x', labelsize=8)
    net(a, 'y')
hd = a.get_legend_handles_labels()
fig.text((xb + wb + gb / 2) / W, 0.252 / H, 'devices in alarm, from', ha='center', va='center', fontsize=8.2)
fig.legend(
    hd[0][::-1],
    hd[1][::-1],
    loc='lower center',
    bbox_to_anchor=((xb + wb + gb / 2 - 0.08) / W, 0.004),
    ncols=2,
    fontsize=8,
    handlelength=1.3,
    columnspacing=0.6,
    handletextpad=0.3,
    borderpad=0,
)
# c: number of devices that a receiver hears
xc = 6.38
wc = W - 0.10 - xc
tag(fig, 6.10, 0.03, 'c', 'F1 score (%)')
a = axes(fig, xc, 0.34, wc, 2 * hb + 0.20)
for f, t, x, y0_ in (
    ('Bay', 'Bay', 0.30, 97.3),
    ('LA', 'LA', 0.49, 92.4),
    ('Bavaria', 'Bav.', 0.10, 87.6),
    ('EastGermany', 'East', 0.60, 77.5),
):
    y = DATA[f'r_design_{f}']
    a.plot([0, 1], y, color=FC[f], marker=FM[f], ms=4.4, mec='white', mew=0.4, lw=1.6, clip_on=False)
    a.text(x, y0_, t, color=FC[f], fontsize=8, ha='center', va='center')
a.set_xlim(-0.18, 1.18)
a.set_ylim(69, 101)
a.set_yticks([70, 80, 90, 100])
a.set_xticks([0, 1])
a.set_xticklabels(['60', 'all'])
net(a, 'y')
a.set_xlabel('devices heard', fontsize=8.2, labelpad=1)
if __name__ == '__main__':
    save(fig, 'fig2_receiver')
