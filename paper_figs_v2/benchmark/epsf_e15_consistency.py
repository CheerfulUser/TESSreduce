"""Why does E15's ePSF line disagree with the eval? Same clean yzo reduction: a bright star and an empty position
through (a) diff_lc(phot_method='epsf'), (b) frame_psf_model().photometry directly, (c) the same after reduce(mask=self.mask)
as E15 does, (d) after injecting one constant source into flux_raw as E15 does."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import VEC, EDGE, precision, empty_positions
from inject_uncatalogued import make_tess, prf_at, render, reduce_quiet
from scipy.ndimage import median_filter
tpf = sys.argv[1]
def slow(f):
    ok = np.isfinite(f); fn = f[ok]/np.nanmedian(f[ok]); return 1e6*np.std(median_filter(fn, 73, mode='nearest'))
t0 = make_tess(tpf, 'yzo', {}); reduce_quiet(t0)
gaia = pd.read_csv(t0._catalogue_path); gx, gy = t0.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
ny, nx = t0.ref.shape; i = np.flatnonzero(np.isfinite(gm) & (gx > 8) & (gx < nx-9) & (gy > 8) & (gy < ny-9))[np.argmin(np.abs(gm[np.flatnonzero(np.isfinite(gm) & (gx > 8) & (gx < nx-9) & (gy > 8) & (gy < ny-9))] - 9.5))]
x, y = float(gx[i]), float(gy[i]); ex, ey = empty_positions(t0, gaia)[5]
t = np.asarray(t0.mjd, float)
fa = np.asarray(t0.diff_lc(diff=False, x=x, y=y, plot=False, phot_method='epsf')[0][1], float)
fb, _ = t0.frame_psf_model().photometry(x, y)
print(f'(a) diff_lc epsf: median {np.nanmedian(fa):.0f}, 1-h {precision(t, fa):.0f}, slow {slow(fa):.0f} | (b) model.photometry: median {np.nanmedian(fb):.0f}, 1-h {precision(t, fb):.0f}, slow {slow(fb):.0f}; max|a-b| {np.nanmax(np.abs(fa-fb)):.3f}', flush=True)
fe, _ = t0.frame_psf_model().photometry(ex, ey); print(f'    empty position: median {np.nanmedian(fe):.2f} counts, scatter {np.nanstd(fe):.2f}', flush=True)
shift = np.nan_to_num(np.asarray(t0.shift, float)); prf0 = prf_at(t0, nx/2, ny/2); mask = np.asarray(t0.mask).copy(); del t0
t1 = make_tess(tpf, 'yzo', {}); t1.reduce(mask=mask); fc, _ = t1.frame_psf_model().photometry(x, y)
print(f'(c) reduce(mask=mask): median {np.nanmedian(fc):.0f}, 1-h {precision(t, fc):.0f}, slow {slow(fc):.0f}', flush=True); del t1
t2 = make_tess(tpf, 'yzo', {}); add = np.array([5000.0 * render(prf0, ex - shift[k, 1], ey - shift[k, 0], (ny, nx)) for k in range(len(t))])
t2.flux = t2.flux + add; t2.flux_raw = t2.flux_raw + add; t2.reduce(mask=mask)
fd, _ = t2.frame_psf_model().photometry(x, y); fi, _ = t2.frame_psf_model().photometry(ex, ey)
print(f'(d) injected + mask: star median {np.nanmedian(fd):.0f}, 1-h {precision(t, fd):.0f}, slow {slow(fd):.0f} | injected source recovered {np.nanmedian(fi)/5000:.3f}, slow {slow(fi):.0f}', flush=True)
m = t2.frame_psf_model(); print(f'    model: bins {m.n_bins}, base sum {m.base.sum():.3f}, flux_scale {m.flux_scale:.3f}, delta rms/base {np.nanstd(m.delta)/np.std(m.base):.3f}', flush=True)
