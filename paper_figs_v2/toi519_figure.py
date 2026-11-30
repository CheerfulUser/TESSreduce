"""TOI-519 b phase-folded transits for sectors 7 (30 min FFIs) and 61 (200 s FFIs): TESSreduce against SPOC 2-min and
the published FFI light curves, each binned to 10 min in phase and offset vertically."""
import json
import os
import numpy as np
from paper_style import plt, fig_width, save, DATA

SERIES = [('tessreduce', r'\textsc{TESSreduce}', 'k'), ('spoc_2min', 'SPOC 2-min', 'royalblue'),
          ('TESS-SPOC', 'TESS-SPOC', 'darkorange'), ('QLP', 'QLP', 'red'), ('TGLC', 'TGLC', 'darkcyan'),
          ('GSFC-ELEANOR-LITE', 'eleanor-lite', 'purple')]
STEP = 0.12


def fold(t, f, period, t0):
    return (((t - t0 + 0.5 * period) % period) - 0.5 * period) * 24


def binned(x, f, width):
    edges = np.arange(-6, 6 + width, width)
    i = np.digitize(x, edges)
    xb = np.array([x[i == k].mean() for k in np.unique(i) if (i == k).sum() > 2])
    fb = np.array([np.nanmedian(f[i == k]) for k in np.unique(i) if (i == k).sum() > 2])
    return xb, fb


fig, axs = plt.subplots(1, 2, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True, sharey=True)
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02)
for ax, sector in zip(axs, (7, 61)):
    st = json.load(open(os.path.join(DATA, f'toi519_s{sector}_stats.json')))
    d = np.load(os.path.join(DATA, f'toi519_s{sector}.npz'))
    n = 0
    for key, lab, c in SERIES:
        if f't_{key}' not in d:
            continue
        x = fold(d[f't_{key}'], d[f'f_{key}'], st['period'], st['t0'])
        oot = np.abs(x) > 1.5 * st['duration'] * 24
        f = d[f'f_{key}'] / np.nanmedian(d[f'f_{key}'][oot]) - n * STEP
        ax.plot(x, f, '.', color=c, ms=1, alpha=0.15, rasterized=True)
        xb, fb = binned(x, f, 10 / 60)
        ax.plot(xb, fb, 'o', color=c, ms=2.5)
        ax.text(2.3, 1.02 - n * STEP, r'%s ($\delta=%.3f$)' % (lab, st[key]['depth']), color=c, va='bottom', fontsize=9)
        n += 1
    ax.set_xlim(-3, 6)
    ax.text(0.03, 0.04, 'Sector %d' % sector, transform=ax.transAxes)
    ax.set_xlabel('Time from mid-transit (h)')
axs[0].set_ylim(1 - (5 * STEP) - 0.15, 1.08)
axs[0].set_ylabel('Normalised flux + offset')
save(fig, 'toi519_comparison_v2.pdf')
