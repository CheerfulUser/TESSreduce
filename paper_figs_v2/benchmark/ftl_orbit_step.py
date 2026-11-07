"""SN 2020ftl S23, post-peak (orbit 2) reference, no kernel: origin of the orbit-1 multiplicative step.
Per window (orbit 1 early/mid/late, orbit 2): the pipeline shifts, the fitted position offsets of real and injected
stars (PSF-derivative terms of the fixed-position scene fit; a systematic offset in orbit 1 means the alignment
differs between orbits), the flux step of injected model-PRF stars against the E16 resampling-bias prediction, and
the local background excess under them. Saves the clean cube and all series to data/ftl_orbit_step.npz."""
import io, contextlib, numpy as np, pandas as pd, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from eval_reduction import empty_positions, EDGE
from inject_uncatalogued import make_tess, prf_at, render, reduce_quiet
from e15_trend_origin import scene_fit
from e16_resampling_correction import resampling_bias
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'
WIN = ((1, 3), (3, 6), (10, 12), (24, 26))
clean = make_tess(TPF, 'ftl', dict(kernel_match=False)); reduce_quiet(clean)
t = np.asarray(clean.mjd, float); td = t - t[0]; ny, nx = clean.ref.shape; nfr = len(t)
shift = np.asarray(clean.shift, float); shift_nan = ~np.isfinite(shift).all(axis=1); shift = np.nan_to_num(shift)
flux_c = np.asarray(clean.flux, np.float32); ref_c = np.asarray(clean.ref, float); err_c = np.asarray(clean.eflux, np.float32) / np.asarray(clean.qe, np.float32); bkg_c = np.asarray(clean.bkg, np.float32)
prf0 = prf_at(clean, nx / 2, ny / 2)
def win(f, a, b): m = (td >= a) & (td < b); return np.nanmedian(f[m])
def wins(f): return ' | '.join(f'd{a}-{b} {win(f, a, b):+8.4f}' for a, b in WIN)
print('pipeline shift dx: ' + wins(shift[:, 1]) + '\npipeline shift dy: ' + wins(shift[:, 0]) + f'\nframes with NaN shift: {shift_nan.sum()}', flush=True)
gaia = pd.read_csv(clean._catalogue_path); gx, gy = clean.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
x0, y0 = [float(np.ravel(v)[0]) for v in clean.wcs.all_world2pix(clean.ra, clean.dec, 0)]
real = []
for i in np.argsort(gm):
    if not (np.isfinite(gm[i]) and gm[i] < 14.5 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1 and np.hypot(gx[i] - x0, gy[i] - y0) > 6): continue
    d = np.hypot(gx - gx[i], gy - gy[i])
    if ((d < 3.5) & (d > 0) & (gm < gm[i] + 2)).any(): continue
    f, off = scene_fit(clean, flux_c + ref_c[None], float(gx[i]), float(gy[i]), prf0, err_c)
    real.append(dict(mag=gm[i], x=gx[i], y=gy[i], f=np.asarray(f, float), off=np.asarray(off, float)))
print(f'A. {len(real)} real stars: flux step relative to day 24-26 (ppm) | fitted position offset x, y (px) per window')
for lo, hi in ((9, 11.5), (11.5, 12.5), (12.5, 13.5), (13.5, 14.5)):
    sel = [r for r in real if lo <= r['mag'] < hi]
    if not sel: continue
    step = np.array([[1e6 * (win(r['f'], a, b) / win(r['f'], 24, 26) - 1) for a, b in WIN] for r in sel])
    ox = np.array([[win(r['off'][:, 0], a, b) for a, b in WIN] for r in sel]); oy = np.array([[win(r['off'][:, 1], a, b) for a, b in WIN] for r in sel])
    print(f'   T {lo:4.1f}-{hi:4.1f} n={len(sel):2d}: ' + ' | '.join(f'd{a}-{b} {np.median(step[:, k]):+6.0f} ({np.median(ox[:, k]):+.3f},{np.median(oy[:, k]):+.3f})' for k, (a, b) in enumerate(WIN)), flush=True)
pos = empty_positions(clean, gaia); rng = np.random.default_rng(3); FL = (1000., 3000., 10000., 30000.)
chosen = []
for p in [pos[k] for k in rng.permutation(len(pos))]:
    if all(np.hypot(p[0] - c[0], p[1] - c[1]) > 12 for c in chosen): chosen.append(p)
    if len(chosen) == 2 * len(FL): break
sources = [dict(x=x, y=y, flux=FL[k % len(FL)]) for k, (x, y) in enumerate(chosen)]
mask0 = np.asarray(clean.mask).copy(); del clean
inj = make_tess(TPF, 'ftl', dict(kernel_match=False)); add = np.zeros((nfr, ny, nx)); mask = mask0.copy(); m2 = mask if mask.ndim == 2 else mask[0]
for s in sources:
    for k in range(nfr): add[k] += s['flux'] * render(prf0, s['x'] - shift[k, 1], s['y'] - shift[k, 0], (ny, nx))
    xi, yi = int(round(s['x'])), int(round(s['y'])); m2[yi - 2:yi + 3, xi - 2:xi + 3] |= 1
inj.flux = inj.flux + add; inj.flux_raw = inj.flux_raw + add
with contextlib.redirect_stdout(io.StringIO()): inj.reduce(mask=mask)
shift_i = np.nan_to_num(np.asarray(inj.shift, float)); dsh = shift_i - shift
print('B. injected-run shift minus clean shift dx: ' + wins(dsh[:, 1]) + '\n   dy: ' + wins(dsh[:, 0]))
bkg_i = np.asarray(inj.bkg, np.float32); flux_i = np.asarray(inj.flux, np.float32); err_i = np.asarray(inj.eflux, np.float32) / np.asarray(inj.qe, np.float32); ref_i = np.asarray(inj.ref, float)
print('   injected stars: flux step vs day 24-26 (ppm) measured / E16 resampling prediction | fitted offset (x,y) | bkg excess 5x5 (e/s)')
out = dict(t=t, shift=shift, shift_inj=shift_i, flux=flux_c, ref=ref_c, err=err_c, bkg=bkg_c, mask=mask0, real_mag=np.array([r['mag'] for r in real]), real_x=np.array([r['x'] for r in real]), real_y=np.array([r['y'] for r in real]),
           real_f=np.array([r['f'] for r in real]), real_off=np.array([r['off'] for r in real]))
for n, s in enumerate(sources):
    xi, yi = int(round(s['x'])), int(round(s['y']))
    f, off = scene_fit(inj, flux_i + ref_i[None], s['x'], s['y'], prf0, err_i); f = np.asarray(f, float); off = np.asarray(off, float)
    b = resampling_bias(prf0, s['x'] - xi, s['y'] - yi, shift_i)
    ex = (bkg_i - bkg_c)[:, yi - 2:yi + 3, xi - 2:xi + 3].sum(axis=(1, 2)).astype(float)
    out[f'inj{n}_f'] = f; out[f'inj{n}_off'] = off; out[f'inj{n}_bias'] = b; out[f'inj{n}_ex'] = ex; out[f'inj{n}_xyf'] = np.array([s['x'], s['y'], s['flux']])
    print(f"   {s['flux']:6.0f} e/s ({s['x']:4.1f},{s['y']:4.1f}): " + ' | '.join(f'd{a}-{b} {1e6 * (win(f, a, b) / win(f, 24, 26) - 1):+6.0f}/{1e6 * (win(bb, a, b) / win(bb, 24, 26) - 1):+6.0f} ({win(off[:, 0], a, b):+.3f},{win(off[:, 1], a, b):+.3f}) {win(ex, a, b):+6.1f}' for (a, b), bb in zip(WIN, [b] * 4)), flush=True)
np.savez_compressed('data/ftl_orbit_step.npz', **out)
