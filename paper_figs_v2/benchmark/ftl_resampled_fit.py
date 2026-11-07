"""Prototype of the resampling-aware scene fit on the saved ftl cube (no kernel, post-peak reference).
Per frame the target column is the pipeline's own operation applied to the model: P_t = S(+s_t)[PRF(phi - s_t)],
normalised so that P_t = P_0 at zero shift. Stars (diff=False): fixed column vs per-frame column, flux step per
window relative to day 24-26. Difference path: diff stamp minus the static term F_ref (P_t - P_0), F_ref from the
reference stamp; static-star residual (ppm of flux) and the SN early 8-h rms."""
import sys, time, numpy as np
from scipy.ndimage import shift as nd_shift
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, prf_at
from fausnaugh_retest import bin8
from tessreduce import scene_photom as sp
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'
WIN = ((1, 3), (3, 6), (10, 12), (24, 26)); SIZE, PAD = 9, 6
NPZ = [a for a in sys.argv[1:] if a.endswith('.npz')]; z = np.load(NPZ[0] if NPZ else 'data/ftl_orbit_step.npz'); t = z['t']; td = t - t[0]; S = z['shift']; flux = z['flux'].astype(float); ref = z['ref']; err = z['err'].astype(float)
tess = make_tess(TPF, 'ftl', {}); ny, nx = ref.shape; prf = prf_at(tess, nx / 2, ny / 2)
x0, y0 = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
def win(f, a, b): m = (td >= a) & (td < b); return np.nanmedian(f[m])
def per_frame_columns(prf, cent, dxdy, size, shifts, step=0.01):
    """(nfr, size*size) resampled target column per frame; shifts are [dy, dx] per frame."""
    big = 2 * PAD + size; c = (big - 1) / 2; sl = slice(PAD, PAD + size)
    key = np.round(np.nan_to_num(shifts) / step).astype(int); uniq, inv = np.unique(key, axis=0, return_inverse=True)
    r0 = prf.locate(c + dxdy[0], c + dxdy[1], (big, big)); r0 = r0 / np.nansum(r0); norm = r0[sl, sl].sum()
    cols = np.empty((len(uniq), size * size))
    for k, u in enumerate(uniq):
        s = u * step
        r = prf.locate(c + dxdy[0] - s[1], c + dxdy[1] - s[0], (big, big)); r = r / np.nansum(r)
        cols[k] = (nd_shift(r, [s[0], s[1]], mode='nearest', order=5)[sl, sl] / norm).ravel()
    return cols[np.asarray(inv).ravel()], len(uniq)
def solve(D, A, E):
    """weighted per-frame solve; A 2D shared or 3D per frame; returns coefficient 0 per frame"""
    nfr = D.shape[0]; D = D.reshape(nfr, -1); E = E.reshape(nfr, -1)
    if A.ndim == 2: A = np.broadcast_to(A, (nfr,) + A.shape)
    good = np.all(np.isfinite(D[np.any(np.isfinite(D), axis=1)]), axis=0)
    Ag = A[:, good]; Dg = np.where(np.isfinite(D[:, good]), D[:, good], 0); Eg = E[:, good]
    W = np.where(np.isfinite(Eg) & (Eg > 0), 1 / Eg ** 2, 0); W[~np.all(np.isfinite(D[:, good]), axis=1)] = 0
    N = np.einsum('tpi,tp,tpj->tij', Ag, W, Ag); b = np.einsum('tpi,tp,tp->ti', Ag, W, Dg)
    out = np.full(nfr, np.nan); live = W.sum(axis=1) > 0
    out[live] = np.einsum('tij,tj->ti', np.linalg.pinv(N[live]), b[live])[:, 0]
    return out
def fit_star(x, y, diff, per_frame, static=False):
    xi, yi = int(round(x)), int(round(y)); h = SIZE // 2; cent = (SIZE - 1) / 2; dxdy = (x - xi, y - yi)
    A0, info = sp.build_design_matrix(prf, cent, dxdy, [], SIZE, poly_order=1 if diff else 2, include_psf_derivatives=True)
    D = flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1].copy(); R = ref[yi - h:yi + h + 1, xi - h:xi + h + 1]; E = err[:, yi - h:yi + h + 1, xi - h:xi + h + 1]
    if not diff: D = D + R[None]
    A = A0
    if per_frame:
        P, nu = per_frame_columns(prf, cent, dxdy, SIZE, S); A = np.repeat(A0[None], len(t), axis=0); A[:, :, 0] = P
        if diff and static:
            Fref = np.linalg.lstsq(A0, R.ravel(), rcond=None)[0][0]
            D = D - Fref * (P - A0[:, 0][None]).reshape(D.shape)
    return solve(D, A, E)
t0 = time.perf_counter(); _, nu = per_frame_columns(prf, (SIZE - 1) / 2, (0.3, -0.2), SIZE, S); print(f'per-frame columns: {nu} unique shifts at 0.01 px, {time.perf_counter() - t0:.1f} s per source', flush=True)
mag, X, Y = z['real_mag'], z['real_x'], z['real_y']
print('A. stars, total flux step vs day 24-26 (ppm): fixed column -> per-frame column')
for lo, hi in ((9, 11.5), (11.5, 12.5), (12.5, 13.5), (13.5, 14.5)) if '--skipA' not in sys.argv else ():
    sel = np.flatnonzero((mag >= lo) & (mag < hi))
    if len(sel) == 0: continue
    st = []
    for k in sel:
        f0 = fit_star(X[k], Y[k], False, False); f1 = fit_star(X[k], Y[k], False, True)
        st.append([[1e6 * (win(f, a, b) / win(f, 24, 26) - 1) for a, b in WIN] for f in (f0, f1)])
    st = np.array(st)
    print(f'   T {lo:4.1f}-{hi:4.1f} n={len(sel):2d}: ' + ' | '.join(f'd{a}-{b} {np.median(st[:, 0, j]):+6.0f} -> {np.median(st[:, 1, j]):+6.0f}' for j, (a, b) in enumerate(WIN)), flush=True)
print('B. difference path, static-star residual (ppm of star flux): fixed -> per-frame column + static term')
for lo, hi in ((9, 11.5), (11.5, 12.5), (12.5, 13.5), (13.5, 14.5)):
    sel = np.flatnonzero((mag >= lo) & (mag < hi))
    if len(sel) == 0: continue
    st = []
    for k in sel:
        xi, yi = int(round(X[k])), int(round(Y[k])); h = SIZE // 2
        A0, _ = sp.build_design_matrix(prf, (SIZE - 1) / 2, (X[k] - xi, Y[k] - yi), [], SIZE, poly_order=1, include_psf_derivatives=True)
        fs = np.linalg.lstsq(A0, ref[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel(), rcond=None)[0][0]
        f0 = fit_star(X[k], Y[k], True, False); f1 = fit_star(X[k], Y[k], True, True, static=True)
        st.append([[1e6 * win(f, a, b) / fs for a, b in WIN] for f in (f0, f1)])
    st = np.array(st)
    print(f'   T {lo:4.1f}-{hi:4.1f} n={len(sel):2d}: ' + ' | '.join(f'd{a}-{b} {np.median(st[:, 0, j]):+6.0f} -> {np.median(st[:, 1, j]):+6.0f}' for j, (a, b) in enumerate(WIN)), flush=True)
for lab, f in (('fixed', fit_star(x0, y0, True, False)), ('per-frame + static', fit_star(x0, y0, True, True, static=True))):
    ok = np.isfinite(f) & (td < 2.5); tb, fb = bin8(td[ok], f[ok])
    print(f'C. SN 2020ftl {lab:20s}: early 8-h rms {np.std(fb - np.mean(fb)):.2f} counts; 8-h means ' + ' '.join(f'{v:+.1f}' for v in fb))
