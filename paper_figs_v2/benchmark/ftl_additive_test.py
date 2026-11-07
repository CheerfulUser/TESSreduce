"""SN 2020ftl S23: is the orbit-1 static-star residual (post-peak reference, no kernel) additive or multiplicative?

A. real isolated stars T 9-14.5: difference-flux residual per window in e/s and in ppm of the star flux, by
   magnitude bin, with the sky level per window. Additive (background) errors give a constant e/s offset; a PSF or
   throughput mismatch gives a constant ppm offset.
B. constant model-PRF stars injected into the raw frames at empty positions (300-30000 e/s), reduced with the same
   settings: their difference flux per window (the PRF is identical in both orbits, so any offset comes from the
   background or alignment) and the local background model excess (injected minus clean reduction) under each star.
"""
import io, contextlib, numpy as np, pandas as pd, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from eval_reduction import empty_positions, EDGE
from inject_uncatalogued import make_tess, prf_at, render, reduce_quiet
from e15_trend_origin import scene_fit
from neighbour_regression import gaia_csv
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'
WIN = ((1, 3), (3, 6), (10, 12), (24, 26))
clean = make_tess(TPF, 'ftl', dict(kernel_match=False)); reduce_quiet(clean)
t = np.asarray(clean.mjd, float); td = t - t[0]; ny, nx = clean.ref.shape; nfr = len(t)
sky = np.nanmedian(np.asarray(clean.bkg, float), axis=(1, 2))
print('sky counts/px per window: ' + ', '.join(f'day {a}-{b} {np.nanmedian(sky[(td >= a) & (td < b)]):.0f}' for a, b in WIN), flush=True)
gaia = pd.read_csv(clean._catalogue_path); gx, gy = clean.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
x0, y0 = [float(np.ravel(v)[0]) for v in clean.wcs.all_world2pix(clean.ra, clean.dec, 0)]
def win(f, a, b): m = (td >= a) & (td < b); return np.nanmedian(f[m])
rows = []
for i in np.argsort(gm):
    if not (np.isfinite(gm[i]) and gm[i] < 14.5 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1 and np.hypot(gx[i] - x0, gy[i] - y0) > 6):
        continue
    d = np.hypot(gx - gx[i], gy - gy[i])
    if ((d < 3.5) & (d > 0) & (gm < gm[i] + 2)).any():
        continue
    f, _ = clean.scene_photometry(float(gx[i]), float(gy[i]), diff=True, snap='fixed', neighbours=False, bkg_poly_order=1)
    f = np.asarray(f, float); fstar = 10 ** (-0.4 * (gm[i] - float(clean.zp)))
    rows.append(dict(mag=gm[i], fstar=fstar, **{f'w{a}_{b}': win(f, a, b) for a, b in WIN}))
df = pd.DataFrame(rows)
print(f'A. {len(df)} real stars: median residual per window, e/s | ppm of star flux')
for lo, hi in ((9, 10.5), (10.5, 11.5), (11.5, 12.5), (12.5, 13.5), (13.5, 14.5)):
    s = df[(df.mag >= lo) & (df.mag < hi)]
    if len(s) == 0: continue
    print(f'   T {lo:4.1f}-{hi:4.1f} n={len(s):3d} (flux ~{np.median(s.fstar):6.0f} e/s): ' + ' | '.join(f'day {a}-{b} {np.median(s[f"w{a}_{b}"]):+7.1f} e/s {1e6 * np.median(s[f"w{a}_{b}"] / s.fstar):+6.0f}' for a, b in WIN), flush=True)
# B. injected constant model-PRF stars
shift = np.nan_to_num(np.asarray(clean.shift, float)); bkg_clean = np.asarray(clean.bkg, np.float32); mask0 = np.asarray(clean.mask).copy()
pos = empty_positions(clean, gaia); rng = np.random.default_rng(3)
pick = [pos[k] for k in rng.permutation(len(pos))]
FL = (300., 1000., 3000., 10000., 30000.)
chosen = []
for p in pick:
    if all(np.hypot(p[0] - c[0], p[1] - c[1]) > 12 for c in chosen):
        chosen.append(p)
    if len(chosen) == 2 * len(FL): break
sources = [dict(x=x, y=y, flux=FL[k % len(FL)]) for k, (x, y) in enumerate(chosen)]
prf0 = prf_at(clean, nx / 2, ny / 2); del clean
inj = make_tess(TPF, 'ftl', dict(kernel_match=False)); add = np.zeros((nfr, ny, nx)); mask = mask0.copy(); m2 = mask if mask.ndim == 2 else mask[0]
for s in sources:
    for k in range(nfr):
        add[k] += s['flux'] * render(prf0, s['x'] - shift[k, 1], s['y'] - shift[k, 0], (ny, nx))
    xi, yi = int(round(s['x'])), int(round(s['y'])); m2[yi - 2:yi + 3, xi - 2:xi + 3] |= 1
inj.flux = inj.flux + add; inj.flux_raw = inj.flux_raw + add
with contextlib.redirect_stdout(io.StringIO()):
    inj.reduce(mask=mask)
bkg_inj = np.asarray(inj.bkg, np.float32); flux_inj = np.asarray(inj.flux, np.float32); err_inj = np.asarray(inj.eflux, np.float32) / np.asarray(inj.qe, np.float32); ref_inj = np.asarray(inj.ref, float)
print('B. injected constant stars: difference flux per window e/s (ppm) | background excess under the star (5x5 sum, injected - clean) e/s')
for s in sources:
    xi, yi = int(round(s['x'])), int(round(s['y']))
    f, _ = scene_fit(inj, flux_inj + ref_inj[None], s['x'], s['y'], prf0, err_inj); f = np.asarray(f, float)
    ex = (bkg_inj - bkg_clean)[:, yi - 2:yi + 3, xi - 2:xi + 3].sum(axis=(1, 2)).astype(float)
    print(f"   {s['flux']:6.0f} e/s at ({s['x']:4.1f},{s['y']:4.1f}): " + ' | '.join(f'day {a}-{b} {win(f, a, b):+6.1f} ({1e6 * win(f, a, b) / s["flux"]:+6.0f}) bkg {win(ex, a, b):+5.1f}' for a, b in WIN), flush=True)
