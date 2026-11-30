"""Why is the ePSF flux ~10 % above the scene flux? Node sums, rendered sums at phases 0 and 0.5, reference fluxes
vs scene fluxes and vs the catalogue, and the ePSF perturbation sum."""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import VEC, EDGE, precision
from neighbour_regression import gaia_csv
import tessreduce as tr
tess = tr.tessreduce(tpf=sys.argv[1], plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec)); tess.reduce()
m = tess.frame_psf_model(); g = m.grid
print('model node sum', g.model.sum(), ' rendered 9x9 sum at phase (0,0):', (g.stamp_weights(0, 0, 9) @ g.model).sum(), ' (0.5,0.5):', (g.stamp_weights(0.5, 0.5, 9) @ g.model).sum(), ' (0.25,0.25):', (g.stamp_weights(0.25, 0.25, 9) @ g.model).sum())
print('13x13 rendered sum at (0,0):', (g.weights(0, 0, 13, 13, 6, 6) @ g.model).sum())
dsum = (g.stamp_weights(0, 0, 9) @ np.nanmedian(m.delta, axis=0)).sum(); print('median delta rendered 9x9 sum (fraction of model):', dsum, ' base rendered sum (flux_scale):', m.flux_scale)
from tessreduce import scene_photom as sp
prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, int(tess.column - tess.size//2 + 45 + 45), int(tess.row - tess.size//2 + 45 + 1), tess._prf_path)
print('scene prf_column sum (normalised to the 9x9 stamp):', sp.prf_column(prf, 4, 0, 0, 9).sum(), ' 13x13 stamp fraction inside 9x9:', (lambda p: p[2:11, 2:11].sum()/p.sum())(prf.locate(6, 6, (13, 13))))
gaia = pd.read_csv(tess._catalogue_path); gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
ny, nx = tess.ref.shape; n = 0
for i in np.argsort(gm):
    if not (np.isfinite(gm[i]) and EDGE < gx[i] < nx-EDGE-1 and EDGE < gy[i] < ny-EDGE-1): continue
    d = np.hypot(gx-gx[i], gy-gy[i])
    if ((d < 3.5) & (d > 0) & (gm < gm[i]+2)).any(): continue
    k = np.argmin(np.hypot(m.cat_x[m.idx]-gx[i], m.cat_y[m.idx]-gy[i]))
    t0 = time.perf_counter(); fe = tess.diff_lc(diff=False, x=float(gx[i]), y=float(gy[i]), plot=False, phot_method='epsf')[0][1]; te = time.perf_counter()-t0
    fs = tess.diff_lc(diff=False, x=float(gx[i]), y=float(gy[i]), plot=False)[0][1]
    fcat = 10**(-0.4*(m.cat_mag[m.idx[k]] - float(tess.zp)))
    print(f'G_RP {gm[i]:.2f}: F_ref {m.F[k]:.0f}  scene {np.nanmedian(fs):.0f}  epsf {np.nanmedian(fe):.0f}  catalogue {fcat:.0f}  | epsf/scene {np.nanmedian(fe)/np.nanmedian(fs):.4f}  F_ref/scene {m.F[k]/np.nanmedian(fs):.4f}  ({te:.1f}s, {precision(np.asarray(tess.mjd,float), fe):.0f} ppm/h)', flush=True)
    n += 1
    if n == 5: break
