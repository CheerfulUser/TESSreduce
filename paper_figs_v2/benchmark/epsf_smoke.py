"""Functional check of frame_psf on yzo: build time, phase bins, photometry of three bright stars vs the scene fit."""
import sys, time, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import precision, VEC, EDGE
from neighbour_regression import gaia_csv
import tessreduce as tr
from scipy.ndimage import median_filter
tpf = sys.argv[1]
tess = tr.tessreduce(tpf=tpf, plot=False, verbose=1, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec))
tess.reduce()
t0 = time.perf_counter(); m = tess.frame_psf_model(); print(f'model built in {time.perf_counter()-t0:.1f}s, {m.n_bins} phase bins, {len(m.idx)} stars, delta rms/model {np.nanstd(m.delta)/np.std(m.grid.model):.3f}', flush=True)
gaia = pd.read_csv(tess._catalogue_path); gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
ny, nx = tess.ref.shape; t = np.asarray(tess.mjd, float); w = max(int(round(0.5/np.nanmedian(np.diff(t))))|1, 3)
n = 0
for i in np.argsort(gm):
    if not (np.isfinite(gm[i]) and EDGE < gx[i] < nx-EDGE-1 and EDGE < gy[i] < ny-EDGE-1): continue
    d = np.hypot(gx-gx[i], gy-gy[i])
    if ((d < 3.5) & (d > 0) & (gm < gm[i]+2)).any(): continue
    t0 = time.perf_counter(); fe, ee = tess.diff_lc(diff=False, x=float(gx[i]), y=float(gy[i]), plot=False, phot_method='epsf')[0][1:]; te = time.perf_counter()-t0
    fs, es = tess.diff_lc(diff=False, x=float(gx[i]), y=float(gy[i]), plot=False)[0][1:]
    def slow(f):
        ok = np.isfinite(f); fn = f[ok]/np.nanmedian(f[ok]); return 1e6*np.std(median_filter(fn, w, mode='nearest'))
    print(f'G_RP {gm[i]:.2f}: scene {precision(t, fs):.0f} ppm/h slow {slow(fs):.0f} | epsf {precision(t, fe):.0f} ppm/h slow {slow(fe):.0f} ({te:.1f}s) | flux ratio epsf/scene {np.nanmedian(fe)/np.nanmedian(fs):.4f} err ratio {np.nanmedian(ee)/np.nanmedian(es):.2f}', flush=True)
    n += 1
    if n == 6: break
