"""SN 2020kyx S25 orbit-step diagnostic: TESSreduce with one reference (orbit_ref=False) and per-orbit references
(orbit_ref=True), with ZTF, on one axis; ISIS on a second panel, scaled + offset onto ZTF r. Dashed line marks the
reference-frame time."""
import matplotlib
matplotlib.use('Agg')
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fausnaugh_retest import bin8, OUT

fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})


def mjy(d):
    return d['t_tr'], d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4))


r0 = np.load(os.path.join(OUT, 'SN2020kyx_orbitref0.npz'))
r1 = np.load(os.path.join(OUT, 'SN2020kyx_orbitref1.npz'))
d = np.load(os.path.join(OUT, 'SN2020kyx.npz'))
t, f0 = mjy(r0)
t1, f1 = mjy(r1)
lo, hi = t.min(), t.max()
t0 = lo
z = pd.read_csv(os.path.join(OUT, 'SN2020kyx_ztf.csv'))
z = z[np.isfinite(z.flux) & (z.mjd > lo) & (z.mjd < hi)]
ti, fi = d['t_isis'], d['f_isis']
m = (ti > lo) & (ti < hi) & np.isfinite(fi)
zr = z[z.fid == 'r']
tbi, fbi = bin8(ti[m], fi[m])
x = np.interp(zr.mjd.values, tbi, fbi)
c = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), zr.flux.values, rcond=None)[0]

fig, axs = plt.subplots(2, 1, figsize=(2 * fw, 1.6 * fw), sharex=True, sharey=True)
axs[0].plot(t - t0, f0, '.', color='tab:blue', ms=1, label='TESSreduce, one reference')
axs[0].plot(t1 - t0, f1, '.', color='tab:red', ms=1, label='TESSreduce, per-orbit references')
axs[1].plot(ti[m] - t0, c[0] * fi[m] + c[1], '.', color='k', ms=1, label='ISIS (scaled to ZTF $r$)')
for ax in axs:
    for b, lab, col in (('r', 'ZTF $r$', 'tab:orange'), ('g', 'ZTF $g$', 'tab:green')):
        s = z[z.fid == b]
        ax.errorbar(s.mjd - t0, s.flux, s.flux_e, fmt='o', color=col, ms=3, lw=0.8, label=lab)
    ax.axvline(float(r0['ref_mjd']) - t0, color='0.5', ls='--', lw=0.8)
    ax.set_ylabel('Flux (mJy)')
    ax.legend(fontsize=6, frameon=False, loc='upper left', markerscale=3)
axs[0].set_title('SN 2020kyx, TESS S25 (dashed: reference frame)', fontsize=8)
axs[1].set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
out = os.path.join(OUT, 'SN2020kyx_orbit_step.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
