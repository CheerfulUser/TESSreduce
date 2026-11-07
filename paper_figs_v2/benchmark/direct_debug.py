"""Why is the package 'direct' path worse than E15's direct_fit? Same stars on yzo: package direct with/without
neighbours, with/without phase binning (exact per-frame offsets), E15 direct_fit, weighted scene fit."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import VEC, EDGE, precision
from neighbour_regression import gaia_csv
from e15_trend_origin import direct_fit
from scipy.ndimage import median_filter
import tessreduce as tr
from tessreduce import scene_photom as sp
tess = tr.tessreduce(tpf=sys.argv[1], plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec)); tess.reduce()
m = tess.frame_psf_model(fit=False)
t = np.asarray(tess.mjd, float); w = max(int(round(0.5/np.nanmedian(np.diff(t))))|1, 3)
def slow(f):
    ok = np.isfinite(f); fn = f[ok]/np.nanmedian(f[ok]); return 1e6*np.std(median_filter(fn, w, mode='nearest'))
gaia = pd.read_csv(tess._catalogue_path); gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
ny, nx = tess.ref.shape; picks = []
for target in (9.0, 11.0, 12.5, 14.0, 15.0):
    cand = np.flatnonzero(np.isfinite(gm) & (gx > EDGE) & (gx < nx-EDGE-1) & (gy > EDGE) & (gy < ny-EDGE-1))
    picks.append(cand[np.argmin(np.abs(gm[cand]-target))])
print(f'bins {m.n_bins}; bin shifts {np.round(m.bin_shift, 3).tolist()}')
for i in picks:
    x, y = float(gx[i]), float(gy[i]); prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, int(tess.column - tess.size//2 + round(x) + 45), int(tess.row - tess.size//2 + round(y) + 1), tess._prf_path)
    fs = np.asarray(tess.diff_lc(diff=False, x=x, y=y, plot=False)[0][1], float)
    f_pkg, _ = m.direct(x, y)
    f_pkg_nn, _ = m.direct(x, y, free_neighbours=False)
    f_e15 = direct_fit(m.frames, m.err, x, y, prf, m.shift)
    near = [(gx[k], gy[k], gm[k]) for k in range(len(gx)) if abs(gx[k]-x) <= 7 and abs(gy[k]-y) <= 7 and np.hypot(gx[k]-x, gy[k]-y) >= 1 and gm[k] < 19.5]
    print(f'G_RP {gm[i]:.2f} ({len(near)} neighbours in stamp+3, brightest {min([n[2] for n in near]) if near else np.nan:.1f}): '
          f'scene {precision(t, fs):.0f}/{slow(fs):.0f} | pkg direct {precision(t, f_pkg):.0f}/{slow(f_pkg):.0f} (flux ratio {np.nanmedian(f_pkg)/np.nanmedian(fs):.3f}) | pkg fixed-neighbours {precision(t, f_pkg_nn):.0f}/{slow(f_pkg_nn):.0f} ({np.nanmedian(f_pkg_nn)/np.nanmedian(fs):.3f}) | E15 direct {precision(t, f_e15):.0f}/{slow(f_e15):.0f} ({np.nanmedian(f_e15)/np.nanmedian(fs):.3f})  [1-h/day ppm]', flush=True)
