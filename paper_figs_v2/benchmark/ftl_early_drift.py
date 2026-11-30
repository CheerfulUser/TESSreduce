"""SN 2020ftl days 0-3 (post-peak reference, no kernel): does the SN's pre-explosion drift follow the static stars?
8-h bins: SN difference flux relative to its day 1-2.5 mean in ppm of the static light at its position (F_ref from the
reference stamp), the median static-star residual (ppm of star flux, fixed-column diff fit), sky and shift."""
import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, prf_at
from tessreduce import scene_photom as sp
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'; SIZE = 9
z = np.load('data/ftl_orbit_step.npz'); t = z['t']; td = t - t[0]; S = z['shift']; flux = z['flux'].astype(float); ref = z['ref']; err = z['err'].astype(float); bkg = z['bkg'].astype(float)
tess = make_tess(TPF, 'ftl', {}); ny, nx = ref.shape; prf = prf_at(tess, nx / 2, ny / 2)
x0, y0 = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
def fit(x, y):
    xi, yi = int(round(x)), int(round(y)); h = SIZE // 2
    A, _ = sp.build_design_matrix(prf, (SIZE - 1) / 2, (x - xi, y - yi), [], SIZE, poly_order=1, include_psf_derivatives=True)
    D = flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1]; E = err[:, yi - h:yi + h + 1, xi - h:xi + h + 1]
    f, _, _ = sp.fit_scene_lightcurve(D, A, pixel_err=E)
    fref = np.linalg.lstsq(A, ref[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel(), rcond=None)[0][0]
    return np.asarray(f, float), fref
fsn, Fsn = fit(x0, y0); print(f'static light at the SN position in the reference: {Fsn:.1f} counts; SN diff median day 1-2.5 {np.nanmedian(fsn[(td > 1) & (td < 2.5)]):.1f}')
stars = [fit(x, y) for x, y in zip(z['real_x'], z['real_y'])]
sky = np.nanmedian(bkg, axis=(1, 2)); edges = np.arange(0, 3.01, 1 / 3)
print(' bin (day)   n   sky   dx      dy     | SN resid ppm of F_ref | star median ppm (16-84) | SN resid counts')
base = np.nanmedian(fsn[(td > 1) & (td < 2.5)])
for a, b in zip(edges[:-1], edges[1:]):
    m = (td >= a) & (td < b) & np.isfinite(fsn)
    if m.sum() < 3: continue
    st = np.array([1e6 * np.nanmedian(f[m]) / fr for f, fr in stars])
    print(f' {a:4.2f}-{b:4.2f} {m.sum():3d} {np.nanmedian(sky[m]):5.0f} {np.nanmedian(S[m, 1]):+.3f} {np.nanmedian(S[m, 0]):+.3f} | {1e6 * (np.nanmedian(fsn[m]) - base) / Fsn:+8.0f} | {np.nanmedian(st):+6.0f} ({np.nanpercentile(st, 16):+6.0f},{np.nanpercentile(st, 84):+6.0f}) | {np.nanmedian(fsn[m]) - base:+6.1f}')
