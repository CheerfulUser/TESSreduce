"""E14b: does the slow field-wide flux scale show the predicted relativistic beaming?

Bright isolated stars of a reduced cutout: scene photometry (fixed PRF, reference added back), each normalised by
its median; the per-frame median over stars is the field flux scale. Its slow part (12-h running median) is
compared with the beaming prediction of e14_beaming.py (B=4): correlation, fitted scale (1 = full amplitude), and
the rms of the slow scale before and after removing the prediction. Scattered-light and other slow systematics are
in the same signal, so a fitted scale near 1 with a clear drop in rms is the evidence.

usage: python3 -u e14b_beaming_check.py <tpf.fits> <label> <variant>
"""
import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import EDGE, VEC  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

tpf, label, variant = sys.argv[1:4]
out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
b = np.load(os.path.join(out, 'e14_beaming.npz'))
tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
tess.reduce()
t = np.asarray(tess.mjd, float)
gaia = pd.read_csv(tess._catalogue_path)
gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
gmag = gaia['RPmag'].values + 0.3561
ny, nx = tess.ref.shape
stars = []
for i in np.argsort(gmag):
    if not (np.isfinite(gmag[i]) and gmag[i] < 12.5 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1):
        continue
    d = np.hypot(gx - gx[i], gy - gy[i])
    if ((d < 3.5) & (d > 0) & (gmag < gmag[i] + 2)).any():
        continue
    stars.append((float(gx[i]), float(gy[i])))
print(f'{len(stars)} bright isolated stars', flush=True)
F = np.array(Parallel(n_jobs=8, backend='threading')(
    delayed(lambda x, y: np.asarray(tess.diff_lc(diff=False, x=x, y=y, plot=False)[0][1], float))(x, y) for x, y in stars))
Fn = F / np.nanmedian(F, axis=1)[:, None]
scale = np.nanmedian(Fn, axis=0) - 1
ok = np.isfinite(scale)
dt = np.nanmedian(np.diff(t))
w = max(int(round(0.5 / dt)) | 1, 3)
slow = median_filter(np.nan_to_num(scale), size=w, mode='nearest')
pred = np.interp(t, b['t'], b['beaming_B4'])
pred = pred - np.median(pred)
# per orbit (the background level and its errors differ by orbit): fit scale and offset per segment
gaps = np.flatnonzero(np.diff(t) > 0.5)
segs = np.split(np.arange(len(t)), gaps + 1)
print(f'slow field scale rms {1e6 * np.std(slow[ok]):.0f} ppm; predicted beaming rms {1e6 * np.std(pred):.0f} ppm, '
      f'corr {np.corrcoef(slow[ok], pred[ok])[0, 1]:+.3f}')
for s in segs:
    s = s[ok[s]]
    if len(s) < 100:
        continue
    A = np.column_stack([pred[s], np.ones(len(s))])
    a = np.linalg.lstsq(A, slow[s], rcond=None)[0]
    r = slow[s] - A @ a
    print(f'  orbit {t[s].min() - t[0]:.1f}-{t[s].max() - t[0]:.1f} d: fitted beaming scale {a[0]:+.2f}; slow rms {1e6 * np.std(slow[s]):.0f} -> {1e6 * np.std(r):.0f} ppm after removing the fitted prediction')
np.savez(os.path.join(out, 'e14b_field_scale.npz'), t=t, scale=scale, slow=slow, pred=pred)
