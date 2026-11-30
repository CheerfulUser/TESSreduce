"""Kernel-matching quality on yzo: the residual difference flux of static bright stars (scene fit on the difference
cube, no neighbours) and its step at day 21.0 (jitter regime change), the slow rms of those residual curves, and
the empty-position false flux, for several kernel settings. usage: python3 -u kernel_star_residuals.py <tpf>"""
import sys, os, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import VEC, EDGE, empty_positions, robust_std
from neighbour_regression import gaia_csv
from scipy.ndimage import median_filter
import tessreduce as tr
tpf = sys.argv[1]
runs = {'no kernel': {}, 'kernel 5 per frame': dict(kernel_match=True), 'kernel 5 smoothed 13': dict(kernel_match=True, kernel_smooth=13),
        'kernel 7 smoothed 13': dict(kernel_match=True, kernel_size=7, kernel_smooth=13)}
for name, kw in runs.items():
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False, **kw)
    tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec))
    t = np.asarray(tess.mjd, float); stop = int(np.searchsorted(t, t[0] + 8))
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce(ref_stop=stop)
    td = t - t[0]; w = max(int(round(0.5 / np.nanmedian(np.diff(t)))) | 1, 3)
    gaia = pd.read_csv(tess._catalogue_path); gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
    ny, nx = tess.ref.shape
    stars = [i for i in np.argsort(gm) if np.isfinite(gm[i]) and gm[i] < 12.5 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1
             and not ((np.hypot(gx - gx[i], gy - gy[i]) < 3.5) & (np.hypot(gx - gx[i], gy - gy[i]) > 0) & (gm < gm[i] + 2)).any()][:30]
    steps, slows, fluxes = [], [], []
    for i in stars:
        f, _ = tess.scene_photometry(float(gx[i]), float(gy[i]), diff=True, snap='fixed', neighbours=False, bkg_poly_order=1)
        f = np.asarray(f, float); F0 = 10 ** (-0.4 * (gm[i] - float(tess.zp)))
        b = np.nanmedian(f[(td >= 20.5) & (td < 21.0)]); a = np.nanmedian(f[(td >= 21.0) & (td < 21.5)])
        steps.append((a - b) / F0); ok = np.isfinite(f); slows.append(robust_std(median_filter(f[ok], w, mode='nearest')) / F0); fluxes.append(F0)
    pos = empty_positions(tess, gaia); fast, slow = [], []
    for x, y in pos:
        f, _ = tess.scene_photometry(x, y, diff=True, snap='fixed', neighbours=False, bkg_poly_order=1); f = np.asarray(f, float); ok = np.isfinite(f)
        fast.append(robust_std(f[ok])); slow.append(robust_std(median_filter(f[ok], w, mode='nearest')))
    print(f'{name:22s}: {len(stars)} stars T<12.5 | residual step at day 21: median {1e6 * np.median(steps):+.0f} ppm of the star flux (IQR {1e6 * np.percentile(steps, 25):+.0f}..{1e6 * np.percentile(steps, 75):+.0f}) | '
          f'residual slow rms {1e6 * np.median(slows):.0f} ppm | empty positions ({len(pos)}): fast {np.median(fast):.2f}, slow {np.median(slow):.2f} counts', flush=True)
