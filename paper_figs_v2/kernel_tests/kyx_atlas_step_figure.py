"""SN 2020kyx S25 vs ATLAS o: each TESS light curve (8-hour bins) fitted to the ATLAS o flux with one scale and one
offset across both orbits (no step term). Top: ATLAS o and each light curve mapped onto it. Bottom: ATLAS minus the
mapped light curve, so a step at the orbit gap shows directly."""
import matplotlib
matplotlib.use('Agg')
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fausnaugh_retest import bin8, OUT

fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})
d = np.load(os.path.join(OUT, 'SN2020kyx.npz'))
k = np.load(os.path.join(OUT, 'SN2020kyx_kernel.npz'))
t = d['t_tr']
a = pd.read_csv(os.path.join(OUT, 'SN2020kyx_atlas.csv'))
s = pd.DataFrame(dict(mjd=a.MJD, flux=a.uJy / 1e3, err=a.duJy / 1e3, fid=a.F))
s = s[(s.fid == 'o') & (s.mjd > t.min()) & (s.mjd < t.max())]
t0 = t.min()
cv = lambda d: (d['t_tr'], d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4)))
fig, ax = plt.subplots(2, 1, figsize=(2 * fw, 1.6 * fw), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
ax[0].errorbar(s.mjd - t0, s.flux, s.err, fmt='s', color='tab:purple', ms=3, lw=0.8, label='ATLAS $o$')
for lab, (tt, ff), col, dx in (('TESSreduce plain', cv(d), 'tab:red', -0.05), ('TESSreduce kernel matched', cv(k), 'tab:blue', 0),
                               ('ISIS', (d['t_isis'], d['f_isis']), 'k', 0.05)):
    m = (tt > t.min()) & (tt < t.max()) & np.isfinite(ff)
    tb, fb = bin8(tt[m], ff[m])
    x = np.interp(s.mjd, tb, fb)
    w = 1 / s.err.values
    A = np.column_stack([x, np.ones_like(x)])
    c = np.linalg.lstsq(A * w[:, None], s.flux.values * w, rcond=None)[0]
    ax[0].plot(tb - t0, c[0] * fb + c[1], '.', color=col, ms=2, label=f'{lab} (scaled)')
    ax[1].errorbar(s.mjd - t0 + dx, s.flux - A @ c, s.err, fmt='o', color=col, ms=2, lw=0.6, label=lab)
for a_ in ax:
    a_.axvline(58995.5 - t0, color='0.5', ls='--', lw=0.8)
ax[1].axhline(0, color='0.5', lw=0.5)
ax[0].set_ylabel('Flux (mJy)')
ax[1].set_ylabel('ATLAS $-$ scaled (mJy)')
ax[1].set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
ax[0].set_title('SN 2020kyx, TESS S25 vs ATLAS $o$ (dashed: orbit gap)', fontsize=8)
ax[0].legend(fontsize=6, frameon=False, markerscale=2)
fig.align_ylabels(ax)
out = os.path.join(OUT, 'SN2020kyx_atlas_step.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
