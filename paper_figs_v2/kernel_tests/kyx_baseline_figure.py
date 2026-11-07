"""SN 2020kyx S25: TESSreduce difference flux is relative to the reference frame, so its zero is set by the SN flux
in that frame. A baseline is taken as the median TESSreduce flux before the SN appears (ATLAS o and ZTF consistent with
zero before day 7 from the sector start) and subtracted. The calibrated light curves (plain and kernel matched) are then
compared with ATLAS o and ZTF r/g with no scaling; ZTF g-r ~ 0 in orbit 2, so TESS, o and r should agree."""
import matplotlib
matplotlib.use('Agg')
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fausnaugh_retest import bin8, OUT

PRE = 7  # days from sector start with ground data consistent with zero
fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})
cv = lambda d: (d['t_tr'], d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4)))
plain = np.load(os.path.join(OUT, 'SN2020kyx.npz'))
kern = np.load(os.path.join(OUT, 'SN2020kyx_kernel.npz'))
t = plain['t_tr']
t0 = t.min()
a = pd.read_csv(os.path.join(OUT, 'SN2020kyx_atlas.csv'))
a = pd.DataFrame(dict(mjd=a.MJD, flux=a.uJy / 1e3, err=a.duJy / 1e3, fid=a.F))
z = pd.read_csv(os.path.join(OUT, 'SN2020kyx_ztf.csv'))
z = z[np.isfinite(z.flux)].rename(columns={'flux_e': 'err'})[['mjd', 'flux', 'err', 'fid']]
ground = pd.concat([a, z])
ground = ground[(ground.mjd > t.min()) & (ground.mjd < t.max())]
pre = ground[ground.mjd < t0 + PRE]
print('ground before day %d: mean %.0f uJy (n=%d)' % (PRE, 1e3 * np.average(pre.flux, weights=pre.err ** -2), len(pre)))

fig, ax = plt.subplots(2, 1, figsize=(2 * fw, 1.6 * fw), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
for lab, d, col in (('TESSreduce plain', plain, 'tab:red'), ('TESSreduce kernel matched', kern, 'tab:blue')):
    tt, ff = cv(d)
    base = np.nanmedian(ff[tt < t0 + PRE])
    ff = ff - base
    tb, fb = bin8(tt, ff)
    ax[0].plot(tt - t0, ff, '.', color=col, ms=1, alpha=0.5, label=f'{lab} (baseline {1e3 * base:+.0f} $\\mu$Jy removed)')
    s = ground[ground.fid == 'o']
    res = s.flux.values - np.interp(s.mjd, tb, fb)
    for o, m in (('orbit 1', s.mjd < 58995.5), ('orbit 2', s.mjd > 58995.5)):
        print('%-26s ATLAS o - TESS %s: median %+4.0f uJy (n=%d)' % (lab, o, 1e3 * np.median(res[m]), m.sum()))
    ax[1].plot(s.mjd - t0, res, 'o', color=col, ms=2, label=lab)
for b, lab, col, mk in (('o', 'ATLAS $o$', 'tab:purple', 's'), ('c', 'ATLAS $c$', 'tab:cyan', 's'),
                        ('r', 'ZTF $r$', 'tab:orange', 'o'), ('g', 'ZTF $g$', 'tab:green', 'o')):
    s = ground[ground.fid == b]
    ax[0].errorbar(s.mjd - t0, s.flux, s.err, fmt=mk, color=col, ms=3, lw=0.8, label=lab)
for a_ in ax:
    a_.axvline(58995.5 - t0, color='0.5', ls='--', lw=0.8)
    a_.axvline(PRE, color='0.5', ls=':', lw=0.8)
ax[1].axhline(0, color='0.5', lw=0.5)
ax[0].set_ylabel('Flux (mJy)')
ax[1].set_ylabel('ATLAS $o$ $-$ TESS (mJy)')
ax[1].set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
ax[0].set_title('SN 2020kyx, TESS S25, no scaling (dashed: orbit gap; dotted: end of baseline)', fontsize=8)
ax[0].legend(fontsize=6, frameon=False, markerscale=3, loc='upper left')
fig.align_ylabels(ax)
out = os.path.join(OUT, 'SN2020kyx_baseline.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
