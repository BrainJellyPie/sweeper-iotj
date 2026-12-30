"""Style of all figures: typeface Inter with 8 to 9 pt at the text width of IEEEtran (516 pt).  The scripts
read figdata.npz and write PDF files in this folder."""

import os, sys, numpy as np, matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_hex
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != 'Inter']
[
    fm.fontManager.addfont(f'{HERE}/{f}')
    for f in sorted(os.listdir(HERE))
    if f.startswith('Inter-') and f.endswith('.ttf')
]  # the typeface lies beside the scripts, as TrueType, which PDF files embed without loss
fm.findfont('Inter', fallback_to_default=False)  # stops here if the typeface is missing
RED, NAVY, OCHRE, GREEN, PLUM, GREY, INK, SUB = (
    '#B3312C',
    '#23508E',
    '#C08418',
    '#23805E',
    '#8A5A9E',
    '#8B9198',
    '#22262B',
    '#5A6068',
)
PAPER, SAND, MIST, ROSE, SAGE, LILAC = '#FBF8F1', '#F6EEDC', '#EAF0F7', '#F9ECE8', '#E9F2EC', '#F2ECF5'
W = 516 / 72.27  # \textwidth of IEEEtran, journal mode, in inches
DATA = np.load(f'{HERE}/figdata.npz')
mpl.rcParams.update(
    {
        'font.family': 'Inter',
        'font.size': 8.5,
        'axes.titlesize': 9,
        'axes.labelsize': 8.5,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.major.pad': 2,
        'ytick.major.pad': 2,
        'axes.labelpad': 2,
        'axes.edgecolor': '#4A4F55',
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'legend.handlelength': 1.6,
        'legend.handletextpad': 0.5,
        'legend.columnspacing': 1.1,
        'mathtext.fontset': 'custom',
        'mathtext.cal': 'Inter',
        'mathtext.tt': 'Inter',
        'mathtext.sf': 'Inter',
        'mathtext.rm': 'Inter',
        'mathtext.it': 'Inter:italic',
        'mathtext.bf': 'Inter:bold',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.dpi': 400,
        'figure.dpi': 200,
        'lines.solid_capstyle': 'round',
        'patch.linewidth': 0.6,
        'hatch.linewidth': 0.5,
    }
)
HEAT = LSC.from_list('heat', ['#F7F4EC', '#F1DDB4', '#E3A965', '#CB6540', '#A32A28', '#6F1420'])  # white to red
SEA = LSC.from_list('sea', ['#F7F8F9', '#D6E0EC', '#9FB6D3', '#5E82B0', '#23508E', '#14305A'])  # white to blue
DIV = LSC.from_list('div', ['#14305A', '#23508E', '#8FA9CB', '#F7F4EC', '#DDA08F', '#B3312C', '#6F1420'])
BEL = LSC.from_list(
    'bel', ['#DCE4EE', '#AFC3DB', '#F3E3BE', '#E7AE62', '#C95540', '#A32A28']
)  # probability of an alarm
OURS = 'Ours'
NAME = dict(
    Ours='SWEEPER',
    LDAMP='Learned AMP',
    MLP='Deep QGT',
    GNN='Bipartite GNN',
    LISTA='LISTA',
    Logistic='Logistic',
    LMMSE='LMMSE',
    Former='Transformer',
    NEBP='Neural-enhanced BP',
    NeuralBP='Neural BP',
    BP='Belief propagation',
    GAMP='GAMP',
    Ising='Ising + Gibbs',
    kNN='Nearest events',
    BoxLS='Box LASSO',
)
COL = dict(Ours=RED, LDAMP=NAVY, MLP=OCHRE, LMMSE=GREEN, Logistic=PLUM, GNN='#5E86BC', BP='#767D85')
MARK = dict(Ours='o', LDAMP='s', MLP='^', LMMSE='D', GNN='P', BP='X')
OVER = dict(Ours=2.5, LDAMP=3, LMMSE=3.1, GNN=3.2, MLP=3.3, BP=3.4)
SIZE = dict(
    Ours=5, LDAMP=3.9, LMMSE=3.5, GNN=3.7, MLP=3.2, BP=3.4
)  # the widest line lies lowest, so that lines which coincide stay visible
DASH = dict(
    Ours='-', LDAMP='-', MLP=(0, (1.4, 0.9)), LMMSE=(0, (5, 1.1, 1.2, 1.1)), GNN=(0, (4, 1.1)), BP=(0, (2.2, 1.1))
)
FIELDS = ['LA', 'Bay', 'Bavaria', 'EastGermany', 'Telecom439', 'Telecom474']
TITLE = ['Los Angeles', 'Bay Area', 'Bavaria', 'East Germany', 'Telecom 439', 'Telecom 474']
SHORT = ['LA', 'Bay', 'Bavaria', 'East', '439', '474']
FC = dict(LA=RED, Bay='#D0704F', Bavaria=NAVY, EastGermany='#5E8FCB', Telecom439='#1F7355', Telecom474='#4E9C7A')
FM = dict(zip(FIELDS, 'osD^vP'))


def tag(
    fig, x, y, s, t='', size=8.5
):  # panel letter in parentheses and short title, x and y in inches from the upper left corner
    H = fig.get_figheight()
    fig.text(x / W, 1 - (y + 0.006) / H, f'({s})', fontsize=8.5, fontweight='semibold', va='top')
    fig.text((x + 0.21) / W, 1 - (y + 0.006) / H, t, fontsize=size, va='top') if t else None


def axes(fig, x, y, w, h):
    H = fig.get_figheight()
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])  # inches, y counted downwards


def net(a, axis='both'):
    a.grid(axis=axis, color='#E8E6E0', lw=0.5)
    a.set_axisbelow(True)


def save(fig, name, lo=7.9):
    bad = audit(fig, lo)
    print(name, 'check:', bad if bad else 'no clipped, overlapping or oversized text')
    fig.savefig(f'{HERE}/{name}.pdf', bbox_inches=None, metadata={'CreationDate': None})
    w, h = fig.get_size_inches()
    if len(sys.argv) > 1:
        fig.savefig(
            f'{sys.argv[1]}/{name}.png', bbox_inches=None, dpi=360
        )  # a bitmap for a quick look, only when a folder is named
    print(f'{name}: {w * 25.4:.1f} x {h * 25.4:.1f} mm, ratio {w / h:.2f} (at least {21 / 9:.2f})')
    assert w / h >= 21 / 9


def tint(c, a):
    r = np.array(to_rgb(c))
    return to_hex(1 - a * (1 - r))


def audit(fig, lo=7.9, hi=10.05):
    """text that overlaps other text, leaves the canvas or has a size outside [lo, hi] pt"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    off = {
        id(l)
        for a in fig.axes
        for x in (a.xaxis, a.yaxis)
        for k in x.get_major_ticks() + x.get_minor_ticks()
        if not min(x.get_view_interval()) - 1e-9 <= k.get_loc() <= max(x.get_view_interval()) + 1e-9
        for l in (k.label1, k.label2)
    }
    T = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip() and id(t) not in off]
    B = [t.get_window_extent(r) for t in T]
    w, h = fig.canvas.get_width_height()
    bad = []
    live = [i for i, t in enumerate(T) if not (t.axes is not None and not t.axes.get_visible())]
    for a, i in enumerate(live):
        b = B[i]
        s = T[i].get_fontsize()
        if not lo <= s <= hi:
            bad.append(('size', round(s, 1), T[i].get_text()[:30]))
        if b.x0 < -1 or b.y0 < -1 or b.x1 > w + 1 or b.y1 > h + 1:
            bad.append(('outside', T[i].get_text()[:30]))
        for j in live[a + 1 :]:
            c = B[j]
            o = min(b.x1, c.x1) - max(b.x0, c.x0)
            v = min(b.y1, c.y1) - max(b.y0, c.y0)
            if (
                o > 1.5
                and v > 0.28 * min(b.height, c.height)
                and T[i].get_rotation() % 90 == 0
                and T[j].get_rotation() % 90 == 0
            ):
                bad.append(('overlap', T[i].get_text()[:24], T[j].get_text()[:24]))
    return bad
