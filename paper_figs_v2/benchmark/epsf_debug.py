"""Debug the ePSF path on TOI-519: an injected 5000-count constant source at a blank position; per-frame
recovered flux with/without neighbours and derivatives, delta_t norms, bin populations, base/F sanity."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import VEC, empty_positions
from inject_uncatalogued import make_tess, prf_at, render, reduce_quiet
from scipy.ndimage import median_filter
tpf, label = sys.argv[1:3]
clean = make_tess(tpf, label, {}); reduce_quiet(clean)
gaia = pd.read_csv(clean._catalogue_path); pos = empty_positions(clean, gaia); shift = np.nan_to_num(np.asarray(clean.shift, float))
ny, nx = clean.ref.shape; nfr = len(clean.mjd); prf0 = prf_at(clean, nx/2, ny/2); x, y = pos[len(pos)//3]
del clean
inj = make_tess(tpf, label, {})
add = np.array([5000.0 * render(prf0, x - shift[k, 1], y - shift[k, 0], (ny, nx)) for k in range(nfr)])
inj.flux = inj.flux + add; inj.flux_raw = inj.flux_raw + add; reduce_quiet(inj)
m = inj.frame_psf_model(verbose=0)
print(f'bins {m.n_bins}; frames per bin: min {np.bincount(m.bin_of_frame).min()} max {np.bincount(m.bin_of_frame).max()}; base sum {m.base.sum():.3f} (model {m.grid.model.sum():.3f}); flux_scale {m.flux_scale:.4f}')
print(f'F: n {len(m.F)}, median F/catalogue {np.nanmedian(m.F / 10**(-0.4*(m.cat_mag[m.idx]-float(inj.zp)))):.3f}, max F {m.F.max():.0f}; delta rms/base {np.nanstd(m.delta)/np.std(m.base):.3f}, max |delta| {np.nanmax(np.abs(m.delta)):.3f} (base max {m.base.max():.3f})')
dn = np.linalg.norm(np.nan_to_num(m.delta), axis=1); print('per-frame |delta| percentiles', np.percentile(dn, [5, 50, 95, 100]).round(3), 'frames with |delta| > 5x median:', int((dn > 5*np.median(dn)).sum()))
for kw in (dict(neighbours=False, derivatives=False), dict(neighbours=False), dict(derivatives=False), {}):
    f, e = m.photometry(x, y, **kw)
    ok = np.isfinite(f); print(f'photometry {kw}: median {np.nanmedian(f)/5000:.3f} of injected, p5/p95 {np.nanpercentile(f,5)/5000:.3f}/{np.nanpercentile(f,95)/5000:.3f}, slow rms {1e6*np.std(median_filter(f[ok]/np.nanmedian(f[ok]), 51, mode="nearest")):.0f} ppm, finite {ok.sum()}')
near = [(k, m.cat_x[m.idx[k]] - x, m.cat_y[m.idx[k]] - y, m.cat_mag[m.idx[k]], m.F[k]) for k in range(len(m.idx)) if abs(m.cat_x[m.idx[k]] - x) <= 7 and abs(m.cat_y[m.idx[k]] - y) <= 7]
print('neighbours within the stamp+3:', [(round(a,1), round(b,1), round(c,1), round(d)) for _, a, b, c, d in near])
# same source through the scene path for reference
fs = inj.diff_lc(diff=False, x=x, y=y, plot=False)[0][1]; print(f'scene fit: median {np.nanmedian(fs)/5000:.3f} of injected')
