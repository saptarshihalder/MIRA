"""Shared look of all figures: Arial (or Liberation Sans, which has the same letter widths), thin marks, one hue per method everywhere, panel labels below the panels."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parents[1] / 'figures'
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'experiments' / 'evidence_pool' / 'results'
INK, INK2, GRID, LIGHT = '#191919', '#666666', '#e3e3e3', '#f4f4f4'
JOINT, FREE, TAB, VOTE = '#257de0', '#f47230', '#00b894', '#6a4ce2'       # joint density, free answers, TabPFN-3.5, one vote per sensor
MM = 1 / 25.4
FONT = next(n for n in ('Arial', 'Liberation Sans', 'DejaVu Sans') if any(f.name == n for f in font_manager.fontManager.ttflist))
W = 134                                                                  # width of the text block of the journal template (mm)
plt.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': f'{FONT}:italic', 'mathtext.bf': f'{FONT}:bold', 'font.family': FONT, 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.5, 'axes.edgecolor': '#9a9a9a', 'axes.linewidth': .6, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'xtick.minor.size': 0, 'ytick.minor.size': 0, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.5,
                     'lines.solid_capstyle': 'round', 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'legend.frameon': False, 'figure.dpi': 200})


def grid(ax, axis='y'):
    ax.grid(True, axis=axis, color=GRID, lw=.5, zorder=0); ax.set_axisbelow(True)


def panel(ax, letter, y=-.34, x=.5):
    ax.text(x, y, f'({letter})', transform=ax.transAxes, ha='center', va='top', fontsize=8, fontweight='bold', color=INK)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=300); plt.close(fig)
