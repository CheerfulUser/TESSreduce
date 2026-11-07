"""Offline analysis of data/ftl_orbit_step.npz.
1. Resampling-bias prediction done properly: the star sits at phase (fx - sx, fy - sy) in the raw frame and the
   frame is shifted by +s, so the model is shift(PRF at the raw phase, +s) fitted with the reference-phase design
   matrix (E16 rendered at the reference phase and then shifted, i.e. a misaligned star: 5x too large).
2. Additive term: pass-2 background under the real faint stars (3x3 mean) minus the surrounding annulus (r 4-6)
   per window, and the same at the injected positions."""
import sys, numpy as np
from scipy.ndimage import shift as nd_shift
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, prf_at
from tessreduce import scene_photom as sp
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'
WIN = ((1, 3), (3, 6), (10, 12), (24, 26)); SIZE, PAD = 9, 6
z = np.load('data/ftl_orbit_step.npz'); t = z['t']; td = t - t[0]
def win(f, a, b): m = (td >= a) & (td < b); return np.nanmedian(f[m])
tess = make_tess(TPF, 'ftl', {}); ny, nx = z['ref'].shape; prf = prf_at(tess, nx / 2, ny / 2)
def bias_proper(fx, fy, shifts):
    big = 2 * PAD + SIZE; c = (big - 1) / 2; cent = (SIZE - 1) / 2; sl = slice(PAD, PAD + SIZE)
    A, _ = sp.build_design_matrix(prf, cent, (fx, fy), [], SIZE, poly_order=2, include_psf_derivatives=True)
    key = np.round(np.asarray(shifts, float) / 0.005).astype(int); uniq, inv = np.unique(key, axis=0, return_inverse=True)
    amp = np.full(len(uniq), np.nan)
    for k, u in enumerate(uniq):
        s = u * 0.005
        img = prf.locate(c + fx - s[1], c + fy - s[0], (big, big)); img = img / np.nansum(img)
        amp[k] = np.linalg.lstsq(A, nd_shift(img, [s[0], s[1]], mode='nearest', order=5)[sl, sl].ravel(), rcond=None)[0][0]
    img0 = prf.locate(c + fx, c + fy, (big, big)); img0 = img0 / np.nansum(img0)
    a0 = np.linalg.lstsq(A, img0[sl, sl].ravel(), rcond=None)[0][0]
    return amp[np.asarray(inv).ravel()] / a0
S = z['shift_inj']
print('1. injected stars: measured step vs day 24-26 (ppm) / proper resampling prediction')
for n in range(8):
    x, y, fl = z[f'inj{n}_xyf']; f = z[f'inj{n}_f']; b = bias_proper(x - round(x), y - round(y), S)
    print(f'   {fl:6.0f} e/s ({x:4.1f},{y:4.1f}): ' + ' | '.join(f'd{a}-{bb} {1e6 * (win(f, a, bb) / win(f, 24, 26) - 1):+6.0f}/{1e6 * (win(b, a, bb) / win(b, 24, 26) - 1):+6.0f}' for a, bb in WIN), flush=True)
mag, X, Y, F = z['real_mag'], z['real_x'], z['real_y'], z['real_f']
print('   real stars: measured step / proper prediction (model PRF, pipeline shift)')
S0 = z['shift']
for lo, hi in ((9, 11.5), (11.5, 12.5), (12.5, 13.5), (13.5, 14.5)):
    sel = np.flatnonzero((mag >= lo) & (mag < hi))
    if len(sel) == 0: continue
    st = np.array([[1e6 * (win(F[k], a, b) / win(F[k], 24, 26) - 1) for a, b in WIN] for k in sel])
    pr = np.array([[1e6 * (win(bb, a, b) / win(bb, 24, 26) - 1) for a, b in WIN] for bb in [bias_proper(X[k] - round(X[k]), Y[k] - round(Y[k]), S0) for k in sel]])
    print(f'   T {lo:4.1f}-{hi:4.1f} n={len(sel):2d}: ' + ' | '.join(f'd{a}-{b} {np.median(st[:, j]):+6.0f}/{np.median(pr[:, j]):+6.0f}' for j, (a, b) in enumerate(WIN)))
bkg = z['bkg'].astype(float); yy, xx = np.mgrid[:ny, :nx]
def hole_bias(x, y):
    r = np.hypot(xx - x, yy - y); core = r < 1.5; ann = (r >= 4) & (r < 6)
    return np.nanmean(bkg[:, core], axis=1) - np.nanmean(bkg[:, ann], axis=1)
print('2. background under the star minus annulus (e/s per px), median per window')
for lo, hi in ((9, 11.5), (11.5, 12.5), (12.5, 13.5), (13.5, 14.5)):
    sel = np.flatnonzero((mag >= lo) & (mag < hi))
    if len(sel) == 0: continue
    hb = np.array([[win(hole_bias(X[k], Y[k]), a, b) for a, b in WIN] for k in sel])
    print(f'   real T {lo:4.1f}-{hi:4.1f} n={len(sel):2d}: ' + ' | '.join(f'd{a}-{b} {np.median(hb[:, j]):+6.2f}' for j, (a, b) in enumerate(WIN)))
hb = np.array([[win(hole_bias(*z[f'inj{n}_xyf'][:2]), a, b) for a, b in WIN] for n in range(8)])
print('   injected positions (clean bkg): ' + ' | '.join(f'd{a}-{b} {np.median(hb[:, j]):+6.2f}' for j, (a, b) in enumerate(WIN)))
sky = np.nanmedian(bkg, axis=(1, 2)); print('   sky: ' + ' | '.join(f'd{a}-{b} {win(sky, a, b):6.0f}' for a, b in WIN))
