"""E2 check: compare the scene-photometry error of stars with what the light curves actually show.

For stars across the magnitude range: formal error (old: temporal residual scatter; new: propagated per-pixel
errors), the robust point-to-point scatter of the light curve after a 12-h running median, and the 1-h precision.
A correct error matches the point-to-point scatter where white noise dominates (faint stars); the 1-h precision
should then be the point-to-point scatter / sqrt(frames per hour).

usage: python3 -u e2_check.py <tpf.fits> <label>
"""
import io
import sys
import contextlib

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

sys.path.insert(0, '.')
sys.path.insert(0, '..')
from eval_reduction import precision, robust_std, EDGE, VEC  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

tpf, label = sys.argv[1:3]
tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
with contextlib.redirect_stdout(io.StringIO()):
    tess.reduce()
t = np.asarray(tess.mjd, float)
dt = np.nanmedian(np.diff(t))
size = max(int(round(0.5 / dt)) | 1, 3)
gaia = pd.read_csv(tess._catalogue_path)
gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
mag = gaia['RPmag'].values + 0.3561
ny, nx = tess.ref.shape
ok = np.isfinite(mag) & (gx > EDGE) & (gx < nx - EDGE - 1) & (gy > EDGE) & (gy < ny - EDGE - 1)
idx = np.flatnonzero(ok)
idx = idx[np.argsort(mag[idx])]
pick = idx[np.unique(np.linspace(0, len(idx) - 1, 14).round().astype(int))]
print(f'frames per hour {1 / 24 / dt:.1f}; empty-position scatter reference from Q2 is ~1.7 counts (yzo)')
print(' mag   flux   e_old   e_new   p2p   e_old/p2p  e_new/p2p   1h_prec  p2p/sqrt(N)')
for i in pick:
    out = {}
    for flag in (False, True):
        tess._scene_pixel_err = flag
        f, e = tess.scene_photometry(float(gx[i]), float(gy[i]), diff=False, snap='fixed', neighbours=False, bkg_poly_order=2)
        out[flag] = (np.asarray(f, float), np.asarray(e, float))
    f = out[False][0]
    good = np.isfinite(f)
    fn = f[good] / np.nanmedian(f[good])
    r = fn / median_filter(fn, size=size, mode='nearest') - 1
    p2p = robust_std(r) * np.nanmedian(f[good])
    prec = precision(t, f) * 1e-6 * np.nanmedian(f[good])
    print(f'{mag[i]:5.2f} {np.nanmedian(f):7.0f} {np.nanmedian(out[False][1]):7.2f} {np.nanmedian(out[True][1]):7.2f} {p2p:6.2f}'
          f'   {np.nanmedian(out[False][1]) / p2p:6.2f}    {np.nanmedian(out[True][1]) / p2p:6.2f}   {prec:7.2f}   {p2p / np.sqrt(1 / 24 / dt):7.2f}', flush=True)
