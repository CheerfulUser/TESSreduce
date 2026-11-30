"""SN 2020kyx S25: does the photometric zero point change between orbits? For the 40 brightest isolated stars in the
reference, the 5x5 aperture flux in each frame (difference + reference) is divided by the reference flux; the median
over stars, per 8-hour bin, is the relative throughput, and -2.5 log10 of it is the zero-point change."""
import matplotlib
matplotlib.use('Agg')
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fausnaugh_retest import bin8, OUT

fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})
d = np.load(os.path.join(OUT, 'SN2020kyx_alignment.npz'))
t, diff, ref = d['mjd'], d['diff'].astype(float), d['ref']
ny, nx = ref.shape
cy, cx = ny // 2, nx // 2
pk = (ref == maximum_filter(ref, size=9)) & np.isfinite(ref)
sy, sx = np.where(pk)
keep = (sy >= 6) & (sy < ny - 6) & (sx >= 6) & (sx < nx - 6) & (np.hypot(sy - cy, sx - cx) > 6)
sy, sx = sy[keep], sx[keep]
o = np.argsort(ref[sy, sx])[::-1][:40]
sy, sx = sy[o], sx[o]
img = diff + ref
ratio = np.array([np.nansum(img[:, y - 2:y + 3, x - 2:x + 3], axis=(1, 2)) / np.nansum(ref[y - 2:y + 3, x - 2:x + 3])
                  for y, x in zip(sy, sx)])
dzp = -2.5 * np.log10(np.nanmedian(ratio, axis=0))
gap = np.argmax(np.diff(t))
print('zero-point change (mag, relative to reference): orbit 1 median %+.4f, orbit 2 median %+.4f' % (
    np.nanmedian(dzp[:gap + 1]), np.nanmedian(dzp[gap + 1:])))
print('orbit 2 first day %+.4f, orbit 1 last day %+.4f' % (np.nanmedian(dzp[(t > t[gap]) & (t < t[gap + 1] + 1)]),
      np.nanmedian(dzp[(t <= t[gap]) & (t > t[gap] - 1)])))
t0 = t.min()
fig, ax = plt.subplots(figsize=(1.5 * fw, fw))
ax.plot(t - t0, dzp, '.', color='k', ms=1)
tb, zb = bin8(t, dzp)
ax.plot(tb - t0, zb, 'o', color='tab:blue', ms=2, label='8 h bins')
ax.axvline(t[gap] - t0, color='0.5', ls='--', lw=0.8)
ax.axhline(0, color='0.5', lw=0.5)
ax.set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
ax.set_ylabel('Zero-point change (mag)')
ax.set_title('SN 2020kyx field, 40 stars, 5$\\times$5 aperture', fontsize=8)
ax.legend(fontsize=6, frameon=False)
out = os.path.join(OUT, 'SN2020kyx_zp_by_orbit.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
