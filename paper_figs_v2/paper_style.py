"""Shared figure style for the TESSreduce v2 paper figures."""
import os
import subprocess
import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

plt.rcParams.update({
    'pgf.texsystem': 'pdflatex',
    'pgf.rcfonts': False,
    'text.usetex': True,
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 300,
})

fig_width_pt = 240.0
inches_per_pt = 1.0 / 72.27
golden_mean = (np.sqrt(5) - 1.0) / 2.0
fig_width = fig_width_pt * inches_per_pt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
PAPER_FIGS = '/Users/rridden/Documents/work/writting/tessreduce_v2__ApJ_/figures'
CMAP = 'cividis'


def colorbar(im, ax, label):
    cax = make_axes_locatable(ax).append_axes('right', '5%', pad=0.05)
    cb = plt.colorbar(im, cax=cax)
    cb.locator = matplotlib.ticker.MaxNLocator(4)
    cb.update_ticks()
    cb.set_label(label)
    return cb


def save(fig, name):
    path = os.path.join(PAPER_FIGS, name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    subprocess.run(['open', path])
    print('saved', path)
