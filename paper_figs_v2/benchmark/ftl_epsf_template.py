"""Per-frame resampled template with the reference ePSF (frame_psf base nodes) versus the model PRF, on SN 2020ftl
(no kernel, single smoothing scale). The template of frame t is S(+s_t)[PSF(phi - s_t)], the pipeline's resampling
applied to the fixed PSF shape; nothing is fitted per frame. Real isolated stars T 9-14.5: total-flux step per window
relative to day 24-26 and difference-path static residual, for fixed / per-frame columns with the model PRF and the
ePSF. usage: python3 -u ftl_epsf_template.py [cube.npz]"""
import sys, time, numpy as np
from scipy.ndimage import shift as nd_shift
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, prf_at, reduce_quiet
from tessreduce import scene_photom as sp
from tessreduce.frame_psf import FramePSFModel
from fields import FIELDS
from eval_reduction import EDGE
import pandas as pd
LABEL = sys.argv[1] if len(sys.argv) > 1 else 'ftl'
TPF = FIELDS[LABEL]['tpf'] if LABEL in FIELDS else '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'
# windows (days from the first frame); the last one is the reference window. yzo: the jitter-regime step at day 21
WIN = {'yzo': ((2, 6), (12, 16), (17, 20.5), (21.5, 25))}.get(LABEL, ((1, 3), (3, 6), (10, 12), (24, 26))); SIZE, PAD = 9, 6
tess = make_tess(TPF, LABEL, dict(kernel_match=False)); reduce_quiet(tess)
t = np.asarray(tess.mjd, float); td = t - t[0]; S = np.nan_to_num(np.asarray(tess.shift, float)); flux = np.asarray(tess.flux, float); ref = np.nan_to_num(np.asarray(tess.ref, float))
err = np.asarray(tess.eflux, float) / np.asarray(tess.qe, float); ny, nx = ref.shape; prf = prf_at(tess, nx / 2, ny / 2)
t0 = time.perf_counter(); m = FramePSFModel(tess, fit=False); m._fit_reference_fluxes(); print(f'reference ePSF fitted in {time.perf_counter() - t0:.0f} s ({len(m.idx)} stars, flux_scale {m.flux_scale:.3f})', flush=True)
grid, g = m.grid, m.base
gaia = pd.read_csv(tess._catalogue_path); gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
x0, y0 = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
keep = []
for i in np.argsort(gm):
    if not (np.isfinite(gm[i]) and gm[i] < 14.5 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1 and np.hypot(gx[i] - x0, gy[i] - y0) > 6): continue
    d = np.hypot(gx - gx[i], gy - gy[i])
    if ((d < 3.5) & (d > 0) & (gm < gm[i] + 2)).any(): continue
    keep.append(i)
    if len(keep) >= 40: break
mag, X, Y = gm[keep], gx[keep], gy[keep]
R0 = WIN[-1]
def win(f, a, b): mm = (td >= a) & (td < b); return np.nanmedian(f[mm])
def render(kind, fx, fy, size):
    """unit-sum image of a star at offset (fx, fy) from the centre of a size x size stamp"""
    if kind == 'prf':
        c = (size - 1) / 2; img = prf.locate(c + fx, c + fy, (size, size))
    else:
        img = (grid.stamp_weights(fx, fy, size) @ g).reshape(size, size)
    return img / np.nansum(img)
def columns(kind, dxdy, shifts=None, step=0.01):
    """target column (fixed) or per-frame resampled columns, plus finite-difference derivative columns"""
    big = 2 * PAD + SIZE; sl = slice(PAD, PAD + SIZE)
    base = render(kind, dxdy[0], dxdy[1], big)[sl, sl]; norm = base.sum()
    eps = 0.01
    dpdx = (render(kind, dxdy[0] + eps, dxdy[1], SIZE) - render(kind, dxdy[0] - eps, dxdy[1], SIZE)).ravel() / (2 * eps)
    dpdy = (render(kind, dxdy[0], dxdy[1] + eps, SIZE) - render(kind, dxdy[0], dxdy[1] - eps, SIZE)).ravel() / (2 * eps)
    if shifts is None:
        return (base / norm).ravel(), dpdx, dpdy
    key = np.round(shifts / step).astype(int); uniq, inv = np.unique(key, axis=0, return_inverse=True)
    cols = np.empty((len(uniq), SIZE * SIZE))
    for k, u in enumerate(uniq):
        s = u * step
        cols[k] = (nd_shift(render(kind, dxdy[0] - s[1], dxdy[1] - s[0], big), [s[0], s[1]], mode='nearest', order=5)[sl, sl] / norm).ravel()
    return cols[np.asarray(inv).ravel()], dpdx, dpdy
def poly_cols(order):
    yy, xx = np.mgrid[:SIZE, :SIZE]; u, v = (xx - (SIZE - 1) / 2) / SIZE, (yy - (SIZE - 1) / 2) / SIZE
    return [(u ** i * v ** j).ravel() for i in range(order + 1) for j in range(order + 1 - i)]
def solve(D, A, E):
    nfr = D.shape[0]; D = D.reshape(nfr, -1); E = E.reshape(nfr, -1)
    if A.ndim == 2: A = np.broadcast_to(A, (nfr,) + A.shape)
    good = np.all(np.isfinite(D[np.any(np.isfinite(D), axis=1)]), axis=0)
    Ag = A[:, good]; Dg = np.where(np.isfinite(D[:, good]), D[:, good], 0); Eg = E[:, good]
    W = np.where(np.isfinite(Eg) & (Eg > 0), 1 / Eg ** 2, 0); W[~np.all(np.isfinite(D[:, good]), axis=1)] = 0
    N = np.einsum('tpi,tp,tpj->tij', Ag, W, Ag); b = np.einsum('tpi,tp,tp->ti', Ag, W, Dg)
    out = np.full(nfr, np.nan); live = W.sum(axis=1) > 0
    out[live] = np.einsum('tij,tj->ti', np.linalg.pinv(N[live]), b[live])[:, 0]
    return out
def fit_star(x, y, kind, per_frame, diff):
    xi, yi = int(round(x)), int(round(y)); h = SIZE // 2; dxdy = (x - xi, y - yi)
    D = flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1].copy(); E = err[:, yi - h:yi + h + 1, xi - h:xi + h + 1]
    if not diff: D = D + ref[yi - h:yi + h + 1, xi - h:xi + h + 1][None]
    P, dpdx, dpdy = columns(kind, dxdy, S if per_frame else None)
    rest = np.column_stack([dpdx, dpdy] + poly_cols(1 if diff else 2))
    if per_frame:
        A = np.concatenate([P[:, :, None], np.broadcast_to(rest, (len(t),) + rest.shape)], axis=2)
    else:
        A = np.column_stack([P, rest])
    return solve(D, A, E)
variants = [('model PRF fixed', 'prf', False), ('model PRF per-frame', 'prf', True), ('ePSF fixed', 'epsf', False), ('ePSF per-frame', 'epsf', True)]
for diff in (False, True):
    print(('B. difference path, static-star residual (ppm of the reference flux)' if diff else f'A. stars, total-flux step relative to day {R0[0]}-{R0[1]} (ppm)') + ': ' + ' / '.join(v[0] for v in variants), flush=True)
    for lo, hi in ((9, 11.5), (11.5, 12.5), (12.5, 13.5), (13.5, 14.5)):
        sel = np.flatnonzero((mag >= lo) & (mag < hi))
        if len(sel) == 0: continue
        res = np.full((len(sel), len(variants), len(WIN)), np.nan)
        for a, k in enumerate(sel):
            for b, (_, kind, pf) in enumerate(variants):
                f = fit_star(X[k], Y[k], kind, pf, diff)
                if diff:
                    fref = fit_star(X[k], Y[k], kind, False, False); fref = win(fref, *R0)
                    res[a, b] = [1e6 * win(f, p, q) / fref for p, q in WIN]
                else:
                    res[a, b] = [1e6 * (win(f, p, q) / win(f, *R0) - 1) for p, q in WIN]
        print(f'   T {lo:4.1f}-{hi:4.1f} n={len(sel):2d}: ' + ' | '.join(f'd{p}-{q} ' + '/'.join(f'{np.median(res[:, b, j]):+6.0f}' for b in range(len(variants))) for j, (p, q) in enumerate(WIN)), flush=True)
