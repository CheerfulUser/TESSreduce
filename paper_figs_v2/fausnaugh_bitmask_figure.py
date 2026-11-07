"""All light curves of one Fausnaugh re-test SN: TESSreduce (top) and ISIS
(bottom) (Fausnaugh et al. 2023), and ZTF r and g (plus ATLAS o when downloaded; c band and high-error o points dropped).
TESSreduce counts are converted to AB mJy with each reduction's zero point. ISIS has no absolute calibration, so it is
mapped onto ZTF r with a scale + offset fit. Only data points are shown."""
import matplotlib
matplotlib.use('Agg')
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fausnaugh_retest import bin8, OUT

name = sys.argv[1] if len(sys.argv) > 1 else 'SN2020kyx'
fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})


def mjy(d):
    return d['t_tr'], d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4))


new = np.load(os.path.join(OUT, f'{name}.npz'))
tn, fn = mjy(new)
lo, hi = tn.min(), tn.max()
t0 = lo

ground = []
for fname, bands in ((f'{name}_ztf.csv', {'r': ('ZTF $r$', 'tab:orange', 'o'), 'g': ('ZTF $g$', 'tab:green', 'o')}),
                     (f'{name}_atlas.csv', {'o': ('ATLAS $o$', 'tab:purple', 's')})):
    path = os.path.join(OUT, fname)
    if not os.path.exists(path):
        continue
    g = pd.read_csv(path)
    if 'uJy' in g:
        g = pd.DataFrame(dict(mjd=g.MJD, flux=g.uJy / 1e3, flux_e=g.duJy / 1e3, fid=g.F))
        # ATLAS: c band dropped (bad in these fields); o points with errors > 3x the median error rejected
        g = g[(g.fid == 'o') & (g.flux_e < 3 * np.median(g.flux_e[g.fid == 'o']))]
    g = g[np.isfinite(g.flux) & (g.mjd > lo) & (g.mjd < hi)]
    for b, sty in bands.items():
        if (g.fid == b).sum():
            ground.append((g[g.fid == b], sty))

# ISIS has no absolute calibration: scale + offset onto ZTF r (8-hour ISIS bins interpolated to the ZTF epochs)
ti, fi = new['t_isis'], new['f_isis']
m = (ti > lo) & (ti < hi) & np.isfinite(fi)
# scale onto ZTF r if it has 5+ points, else ATLAS o (both closest to the TESS band)
zlab, zr = next(((sty[0], s) for pref in ('ZTF $r$', 'ATLAS $o$') for s, sty in ground if sty[0] == pref and len(s) >= 5),
                (None, None))
tbi, fbi = bin8(ti[m], fi[m])
x = np.interp(zr.mjd.values, tbi, fbi)
c = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), zr.flux.values, rcond=None)[0]
print('ISIS scaled to', zlab)

# TESSreduce flux is relative to its reference frame, so remove a baseline. If the sector has 1+ day of frames before
# the first ground detection (5 sigma, any band, minus 1 day), the baseline is the median TESSreduce flux there.
# Otherwise it is the median offset to the ZTF r / ATLAS o points (scale fixed at 1: both calibrated, bands close).
gall = pd.concat([s for s, _ in ground]) if ground else pd.DataFrame(columns=['mjd', 'flux', 'flux_e'])
det = gall[gall.flux > 5 * gall.flux_e]
first = det.mjd.min() - 1 if len(det) else hi
if (tn < first).any() and np.ptp(tn[tn < first]) >= 1:
    base = np.nanmedian(fn[tn < first])
    blab = 'pre-detection baseline'
else:
    tbn, fbn = bin8(tn, fn)
    base = -np.nanmedian(zr.flux.values - np.interp(zr.mjd.values, tbn, fbn))
    blab = f'offset to {zlab}'
fn = fn - base
print('baseline %+.0f uJy (%s)' % (1e3 * base, blab))

fig, axs = plt.subplots(2, 1, figsize=(2 * fw, 1.6 * fw), sharex=True, sharey=True)
axs[0].plot(tn - t0, fn, '.', color='tab:blue', ms=1, label='TESSreduce (zero point %.2f, %s %+.0f $\\mu$Jy removed)' % (float(new['zp']), blab, 1e3 * base))
axs[1].plot(ti[m] - t0, c[0] * fi[m] + c[1], '.', color='k', ms=1, label=f'ISIS (scaled to {zlab})')
for ax in axs:
    for s, (lab, col, mk) in ground:
        ax.errorbar(s.mjd - t0, s.flux, s.flux_e, fmt=mk, color=col, ms=3, lw=0.8, label=lab)
    ax.set_ylabel('Flux (mJy)')
    ax.legend(fontsize=6, frameon=False, loc='upper left', markerscale=3)
ax = axs[1]
axs[0].set_title(f'{name.replace("SN", "SN ")}, TESS S{int(new["sector"])}', fontsize=8)
ax.set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
out = os.path.join(OUT, f'{name}_lc.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
