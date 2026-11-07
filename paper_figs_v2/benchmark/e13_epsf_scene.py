"""E13: per-frame empirical PSF for the scene photometry.

The fixed model PRF cannot follow the frame-to-frame PSF change from intra-exposure jitter (E12: the scene residuals
track the quaternion jitter RMS, aperture sums do not), which is why a 3x3 aperture beats the scene fit on bright
stars. Here the PSF of every frame is fitted empirically from all the stars in the aligned cube:

  ePSF_t = PRF_model + delta_t on a 2x oversampled 11x11 grid (23x23 = 529 node values), rendered at each star by
  bilinear interpolation. With star positions fixed (aligned cube) and star fluxes F_k known from a reference fit,
  the model of frame t is  S_t = A delta_t + sum_k F_k P_k + B c_t  with A = sum_k F_k W_k (W_k the rendering
  weights of star k, fixed) and B a background basis (level + gradients). A is the same for every frame, so one
  normal-equation factorisation serves all frames; delta_t is ridge-regularised toward 0 and pixels are weighted
  by the frame's error image.

Photometry per star and frame then uses that frame's ePSF (target column + first derivatives + 2nd-order background),
and, for the test, the target is left out of the ePSF fit (leave-one-out). Compared on the 1-h precision with the
fixed-PRF scene fit, 3x3 and 5x5 apertures, and with field cotrending applied to each.

usage: python3 -u e13_epsf_scene.py <tpf.fits> <label> <variant> [ridge]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sps
from joblib import Parallel, delayed
from scipy.ndimage import median_filter, shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import precision, EDGE, VEC  # noqa: E402
from e4_common_mode import detrend  # noqa: E402
from e12_pipeline_scaling import aperture  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402

HALF = 5.5          # ePSF grid covers offsets -HALF..HALF px
OVER = 2            # oversampling
STAMP = 9
MAG_FIT = 15.0      # stars used to fit the ePSF
MAG_TEST = 14.0


class EPSFGrid:
    """2x-oversampled ePSF node grid and bilinear rendering weights for a star at a sub-pixel offset."""

    def __init__(self, prf, half=HALF, over=OVER):
        self.step = 1.0 / over
        self.nodes = np.arange(-half, half + 1e-9, self.step)      # 23 for half 5.5, over 2
        self.n = len(self.nodes)
        # model PRF sampled at the node offsets: pixel-integrated PRF value at pixel offset (u, v) from the star
        cent = (13 - 1) / 2
        g = np.zeros((self.n, self.n))
        for iy, v in enumerate(self.nodes):
            for ix, u in enumerate(self.nodes):
                # a pixel at integer offset (round) from a star displaced by the fractional part
                fu, fv = u - np.round(u), v - np.round(v)
                st = prf.locate(cent - fu, cent - fv, (13, 13))
                st = st / np.nansum(st)
                g[iy, ix] = st[int(cent + np.round(v)), int(cent + np.round(u))]
        self.model = g.ravel()

    def weights(self, dx, dy, ny=STAMP, nx=STAMP, cy=None, cx=None):
        """Sparse (ny*nx, n*n) bilinear weights of a star at offset (dx, dy) from the stamp centre (or from (cy, cx))."""
        cy = (ny - 1) / 2 if cy is None else cy
        cx = (nx - 1) / 2 if cx is None else cx
        yy, xx = np.mgrid[0:ny, 0:nx]
        u = (xx - cx - dx).ravel()          # pixel offset from the star
        v = (yy - cy - dy).ravel()
        fu = (u - self.nodes[0]) / self.step
        fv = (v - self.nodes[0]) / self.step
        iu, iv = np.floor(fu).astype(int), np.floor(fv).astype(int)
        au, av = fu - iu, fv - iv
        ok = (iu >= 0) & (iu < self.n - 1) & (iv >= 0) & (iv < self.n - 1)
        rows, cols, vals = [], [], []
        pix = np.flatnonzero(ok)
        for ddu, ddv, w in ((0, 0, (1 - au) * (1 - av)), (1, 0, au * (1 - av)), (0, 1, (1 - au) * av), (1, 1, au * av)):
            rows.append(pix)
            cols.append((iv[ok] + ddv) * self.n + iu[ok] + ddu)
            vals.append(w[ok])
        return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ny * nx, self.n * self.n))


def background_basis(ny, nx):
    yy, xx = np.mgrid[0:ny, 0:nx]
    return np.column_stack([np.ones(ny * nx), (xx.ravel() - nx / 2) / nx, (yy.ravel() - ny / 2) / ny])


def fit_star_fluxes(image, grid, stars, flux0, ridge=0.1):
    """Amplitudes of all stars on one image with the model PRF (positions fixed), ridge toward flux0."""
    ny, nx = image.shape
    cols = [grid.weights(x - (nx - 1) / 2, y - (ny - 1) / 2, ny, nx) @ grid.model for x, y, _ in stars]
    A = np.column_stack(cols + [background_basis(ny, nx)])
    d = image.ravel()
    ok = np.isfinite(d)
    lam = ridge * np.r_[1.0 / np.maximum(flux0, 1) ** 2 * np.median(np.maximum(flux0, 1)) ** 2, np.zeros(3)]
    ATA = A[ok].T @ A[ok] + np.diag(lam)
    rhs = A[ok].T @ d[ok] + lam * np.r_[flux0, np.zeros(3)]
    return np.linalg.solve(ATA, rhs)[:len(stars)]


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    ridge = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    weighted = os.environ.get('E13_WEIGHTED', '0') == '1'      # per-star fit weighted by the frame's error image
    noderiv = os.environ.get('E13_NODERIV', '0') == '1'        # no first-derivative columns in the per-star fit
    tag = f'ridge{ridge:g}' + ('_w' if weighted else '') + ('_nd' if noderiv else '')
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    os.makedirs(out, exist_ok=True)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    tess.reduce()
    t = np.asarray(tess.mjd, float)
    ny, nx = tess.ref.shape
    nfr = len(t)
    t0 = time.perf_counter()
    cat = tess._scene_neighbour_cat()
    gx, gy, gmag = cat['x'].values, cat['y'].values, cat['mag'].values
    inside = (gx > 2) & (gx < nx - 3) & (gy > 2) & (gy < ny - 3) & np.isfinite(gmag) & (gmag < MAG_FIT)
    stars = list(zip(gx[inside], gy[inside], gmag[inside]))
    flux0 = 10 ** (-0.4 * (gmag[inside] - float(tess.zp)))
    prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, int(np.clip(tess.column - tess.size // 2 + nx // 2 + 45, 45, 2090)),
                        int(np.clip(tess.row - tess.size // 2 + ny // 2 + 1, 10, 2040)), tess._prf_path)
    grid = EPSFGrid(prf)
    print(f'{len(stars)} stars brighter than {MAG_FIT} in the ePSF fit; grid {grid.n}x{grid.n}', flush=True)

    # star image per frame: aligned frame minus background = tess.flux + ref
    ref = np.nan_to_num(np.asarray(tess.ref, float))
    S = np.asarray(tess.flux, float) + ref[None]
    F = fit_star_fluxes(ref, grid, stars, flux0)
    F = np.where(np.isfinite(F) & (F > 0), F, flux0)
    print(f'reference star fluxes fitted ({time.perf_counter() - t0:.0f}s); brightest {F.max():.0f} counts', flush=True)

    # design matrix of the ePSF perturbation (same for every frame) and the static model
    Wk = [grid.weights(x - (nx - 1) / 2, y - (ny - 1) / 2, ny, nx) for x, y, _ in stars]
    A = sum(f * w for f, w in zip(F, Wk)).toarray()                 # (npix, n^2)
    static = A @ grid.model                                          # sum_k F_k P_k
    B = background_basis(ny, nx)
    M = np.column_stack([A, B])
    # pixel weights from the error image (median over frames) and the saturated/strap mask
    err = np.nanmedian(np.asarray(tess.eflux, float), axis=0).ravel() if getattr(tess, 'eflux', None) is not None else np.ones(ny * nx)
    err = np.where(np.isfinite(err) & (err > 0), err, np.nanmedian(err))
    satmask = ((np.asarray(tess.mask) & 2) > 0).ravel()
    w = 1.0 / err ** 2
    w[satmask] = 0
    lam = np.r_[np.full(grid.n ** 2, ridge * np.median(w) * np.median(np.abs(A).sum(axis=0))), np.zeros(3)]
    MtW = M.T * w
    N = MtW @ M + np.diag(lam)
    Ninv = np.linalg.inv(N)
    print(f'normal matrix {N.shape} built ({time.perf_counter() - t0:.0f}s)', flush=True)

    def solve_frames(resid, Ninv_, MtW_):
        X = np.nan_to_num(resid)                 # (nfr, npix)
        return (Ninv_ @ (MtW_ @ X.T)).T          # (nfr, n^2 + 3)

    resid = S.reshape(nfr, -1) - static[None]
    coef = solve_frames(resid, Ninv, MtW)
    delta = coef[:, :grid.n ** 2]
    print(f'per-frame ePSF solved for {nfr} frames ({time.perf_counter() - t0:.0f}s); rms delta/model {np.std(delta) / np.std(grid.model):.3f}', flush=True)

    # test stars: isolated, brighter than MAG_TEST
    test = []
    for i in np.argsort(gmag):
        if not (np.isfinite(gmag[i]) and gmag[i] < MAG_TEST and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1):
            continue
        d = np.hypot(gx - gx[i], gy - gy[i])
        if ((d < 3.5) & (d > 0) & (gmag < gmag[i] + 2)).any():
            continue
        test.append(i)
    print(f'{len(test)} isolated test stars', flush=True)
    sidx = {k: j for j, k in enumerate(np.flatnonzero(inside))}

    # raw frames for the apertures (as E12)
    Sh = np.asarray(tess.shift, float)
    Sh[~np.isfinite(Sh)] = 0
    raw = np.asarray(tess.flux_raw, float) / tess.qe
    bkg_back = np.array([nd_shift(np.nan_to_num(tess.bkg[i]), [-Sh[i, 0], -Sh[i, 1]], mode='nearest', order=3) for i in range(nfr)])
    sub = raw - bkg_back
    poly = np.column_stack(sp.polynomial_columns(STAMP, 2))
    h = STAMP // 2

    def one(i):
        x, y = float(gx[i]), float(gy[i])
        xi, yi = int(round(x)), int(round(y))
        dx, dy = x - xi, y - yi
        D = S[:, yi - h:yi + h + 1, xi - h:xi + h + 1].reshape(nfr, -1)
        Wt = grid.weights(dx, dy)                                        # (81, n^2)
        p0 = Wt @ grid.model
        Wx = (grid.weights(dx + 0.01, dy) - grid.weights(dx - 0.01, dy)) / 0.02
        Wy = (grid.weights(dx, dy + 0.01) - grid.weights(dx, dy - 0.01)) / 0.02
        # neighbours in the stamp (fixed fluxes) rendered with the frame's ePSF
        near = [(j, gx[j] - xi, gy[j] - yi) for j in np.flatnonzero(inside) if j != i and abs(gx[j] - xi) <= h + 3 and abs(gy[j] - yi) <= h + 3]
        Wn = sum(F[sidx[j]] * grid.weights(ddx, ddy) for j, ddx, ddy in near) if near else None
        # leave the target out of the ePSF fit: refit delta without its column contribution
        if i in sidx:
            k = sidx[i]
            Ak = F[k] * Wk[k].toarray()
            Mk = M.copy()
            Mk[:, :grid.n ** 2] -= Ak
            MtWk = Mk.T * w
            Nk = MtWk @ Mk + np.diag(lam)
            resid_k = resid + (Ak @ grid.model)[None]                 # static model without the target
            dlt = solve_frames(resid_k, np.linalg.inv(Nk), MtWk)[:, :grid.n ** 2]
        else:
            dlt = delta
        f_fixed = np.full(nfr, np.nan)
        f_epsf = np.full(nfr, np.nan)
        E = (np.asarray(tess.eflux, float)[:, yi - h:yi + h + 1, xi - h:xi + h + 1].reshape(nfr, -1)
             if weighted and getattr(tess, 'eflux', None) is not None else None)
        cols0 = [p0] + ([] if noderiv else [Wx @ grid.model, Wy @ grid.model]) + [poly]
        A0 = np.column_stack(cols0)
        for tt in range(nfr):
            d = D[tt]
            if not np.all(np.isfinite(d)):
                continue
            if Wn is not None:
                d = d - Wn @ (grid.model + dlt[tt])
                d0 = D[tt] - Wn @ grid.model
            else:
                d0 = d
            e = grid.model + dlt[tt]
            At = np.column_stack([Wt @ e] + ([] if noderiv else [Wx @ e, Wy @ e]) + [poly])
            if E is not None and np.all(np.isfinite(E[tt])) and np.all(E[tt] > 0):
                wv = 1.0 / E[tt]
                f_fixed[tt] = np.linalg.lstsq(A0 * wv[:, None], d0 * wv, rcond=None)[0][0]
                f_epsf[tt] = np.linalg.lstsq(At * wv[:, None], d * wv, rcond=None)[0][0]
            else:
                f_fixed[tt] = np.linalg.lstsq(A0, d0, rcond=None)[0][0]
                f_epsf[tt] = np.linalg.lstsq(At, d, rcond=None)[0][0]
        xr, yr = x - Sh[:, 1], y - Sh[:, 0]
        f_ap3 = np.array([aperture(sub[j:j + 1], xr[j], yr[j], 1)[0] for j in range(nfr)])
        return dict(mag=float(gmag[i]), x=x, y=y, fixed=f_fixed, epsf=f_epsf, ap3=f_ap3)

    res = Parallel(n_jobs=8, backend='threading')(delayed(one)(i) for i in test)
    print(f'photometry done ({time.perf_counter() - t0:.0f}s)', flush=True)
    # cotrending (leave-one-out field vector) for each method
    rows = []
    for key in ('fixed', 'epsf', 'ap3'):
        Fm = np.array([r[key] for r in res])
        R = np.array([detrend(t, f) for f in Fm])
        good = np.all(np.isfinite(R), axis=0)
        for k, r in enumerate(res):
            others = np.delete(np.arange(len(res)), k)
            cm = np.median(R[others][:, good] / np.std(R[others][:, good], axis=1)[:, None], axis=0)
            Bc = np.column_stack([cm, np.ones(good.sum())])
            rr = R[k][good] - Bc @ np.linalg.lstsq(Bc, R[k][good], rcond=None)[0]
            if key == 'fixed':
                rows.append(dict(mag=r['mag'], x=r['x'], y=r['y']))
            rows[k][key] = precision(t, Fm[k])
            rows[k][key + '_cotrend'] = precision(t[good], 1 + rr)
    # day-scale stability: rms of the 12-h running median of each star's normalised light curve (no detrending)
    wdw = max(int(round(0.5 / np.nanmedian(np.diff(t)))) | 1, 3)
    fl = {}
    for key in ('fixed', 'epsf', 'ap3'):
        fl[key] = np.array([r[key] for r in res])
        for k, r in enumerate(res):
            f = fl[key][k]
            ok = np.isfinite(f)
            fn = f[ok] / np.nanmedian(f[ok])
            rows[k][key + '_slow_ppm'] = 1e6 * np.std(median_filter(fn, size=wdw, mode='nearest'))
    np.savez(os.path.join(out, f'e13_fluxes_{tag}.npz'), t=t, mags=np.array([r['mag'] for r in res]), **fl)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f'e13_stars_{tag}.csv'), index=False)
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 14)):
        s_ = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s_):
            print(f'  slow (day-scale) rms T {lo}-{hi}: fixed {np.nanmedian(s_.fixed_slow_ppm):.0f} | ePSF {np.nanmedian(s_.epsf_slow_ppm):.0f} | 3x3 {np.nanmedian(s_.ap3_slow_ppm):.0f} ppm', flush=True)
    np.savez(os.path.join(out, f'e13_epsf_{tag}.npz'), t=t, delta=delta, model=grid.model, nodes=grid.nodes, F=F)
    print(f'variant {tag}')
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 14)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s):
            print(f'  T {lo}-{hi}: n={len(s)} fixed PRF {np.nanmedian(s.fixed):.0f} | ePSF {np.nanmedian(s.epsf):.0f} | 3x3 {np.nanmedian(s.ap3):.0f} ppm'
                  f' || cotrended: fixed {np.nanmedian(s.fixed_cotrend):.0f} | ePSF {np.nanmedian(s.epsf_cotrend):.0f} | 3x3 {np.nanmedian(s.ap3_cotrend):.0f}', flush=True)
    print(f'total {time.perf_counter() - t0:.0f}s', flush=True)
