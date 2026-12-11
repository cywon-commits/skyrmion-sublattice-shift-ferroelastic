"""Common style for all paper figures (guide P3: one place for fonts, sizes, colours, line widths).
Figures are made at their final printed width (single column 3.375 in, double column 7.0 in), so the font sizes here are the printed sizes.
Colour meaning is fixed across the whole set:
  sublattice A  BLUE    (solid)      sublattice C  ORANGE (dashed)     sublattice B  GREY (dotted)
  lattice data  INK (black markers)  continuum / analytic  lines
Saving: vector PDF with TrueType fonts (pdf.fonttype 42), maps rasterized at 600 dpi, plus a PNG preview."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COL1, COL2 = 3.375, 7.0
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'
GREY, INK, INK2 = '#8c8c8c', '#191919', '#666666'
MK = dict(ms=4, mec='white', mew=0.8)

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 1.2, 'lines.markersize': 4, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.handlelength': 1.8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'figure.constrained_layout.use': True,
    'figure.constrained_layout.h_pad': 0.02, 'figure.constrained_layout.w_pad': 0.02, 'mathtext.fontset': 'dejavusans', 'font.family': 'DejaVu Sans'})


def label(ax, text, title=''):
    """Panel label '(a)' in bold at the upper left, an optional short title after it."""
    ax.set_title(f'({text}) ' + title if title else f'({text})', loc='left', fontsize=8, pad=3)
    ax.title.set_fontweight('normal')
    t = ax.title; t.set_text(t.get_text())


def save(fig, name):
    fig.savefig(f'figures/{name}.pdf'); fig.savefig(f'figures/{name}.png', dpi=300)
