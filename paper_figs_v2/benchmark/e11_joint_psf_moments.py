"""E11: per-frame PSF second-moment correction shared by all stars of the frame.

Intra-exposure jitter smears the PRF differently in every frame (E4-E10: the common mode is multiplicative and
tracks the quaternion jitter RMS). Model: PRF_t = PRF + s_xx(t) d2PRF/dx2 + s_yy(t) d2PRF/dy2 + s_xy(t) d2PRF/dxdy,
with the three moments per frame estimated jointly from the residuals of all bright isolated stars of that frame
(hundreds of pixels for three numbers), then every star refitted per frame with PRF_t (plus first derivatives and
a 2nd-order polynomial background). Leave-one-out: the moments used for a star are estimated without it.

Compared on the 1-h precision with the raw fixed-PRF fit and with field cotrending (E6 vector) of the same stars.

usage: python3 -u e11_joint_psf_moments.py <tpf.fits> <label> <variant>
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import precision, EDGE, VEC  # noqa: E402
from e4_common_mode import detrend  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402

SIZE = 9
EPS = 0.01
MAG_MAX = 14.0
N_ITER = 2


def columns(prf, dx, dy):
    cent = (SIZE - 1) / 2
    p = lambda a, b: sp.prf_column(prf, cent, dx + a, dy + b, SIZE)
    p0 = p(0, 0)
    dpx = (p(EPS, 0) - p(-EPS, 0)) / (2 * EPS)
    dpy = (p(0, EPS) - p(0, -EPS)) / (2 * EPS)
    dxx = (p(EPS, 0) + p(-EPS, 0) - 2 * p0) / EPS ** 2
    dyy = (p(0, EPS) + p(0, -EPS) - 2 * p0) / EPS ** 2
    dxy = (p(EPS, EPS) - p(EPS, -EPS) - p(-EPS, EPS) + p(-EPS, -EPS)) / (4 * EPS ** 2)
    poly = np.column_stack(sp.polynomial_columns(SIZE, 2))
    return p0, np.column_stack([dpx, dpy]), np.column_stack([dxx, dyy, dxy]), poly


def star_data(tess, x, y):
    xi, yi = int(round(x)), int(round(y))
    h = SIZE // 2
    col = int(np.clip(tess.column - int(tess.size // 2) + xi + 45, 45, 2090))
    row = int(np.clip(tess.row - int(tess.size // 2) + yi + 1, 10, 2040))
    prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)
    D = (tess.flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1] + tess.ref[yi - h:yi + h + 1, xi - h:xi + h + 1]).reshape(len(tess.flux), -1)
    return np.asarray(D, float), columns(prf, x - xi, y - yi)


def fit_fixed(D, p0, d1, poly):
    A = np.column_stack([p0, d1, poly])
    ok = np.all(np.isfinite(D), axis=1)
    c = np.full((A.shape[1], len(D)), np.nan)
    c[:, ok] = np.linalg.lstsq(A, D[ok].T, rcond=None)[0]
    return c, A


def moments_per_frame(stars, flux, resid, exclude=None):
    """s_t (3,) per frame from sum_k F_k,t^2 D2_k^T D2_k s = sum_k F_k,t D2_k^T r_k,t over the stars."""
    nfr = flux.shape[1]
    G = np.zeros((nfr, 3, 3))
    b = np.zeros((nfr, 3))
    for k, (D, (p0, d1, d2, poly)) in enumerate(stars):
        if exclude is not None and k == exclude:
            continue
        f = flux[k]
        ok = np.isfinite(f) & np.isfinite(resid[k]).all(axis=1)
        M = d2.T @ d2                                   # (3, 3)
        G[ok] += (f[ok] ** 2)[:, None, None] * M[None]
        b[ok] += f[ok, None] * (resid[k][ok] @ d2)
    s = np.full((nfr, 3), np.nan)
    good = np.linalg.cond(G) < 1e12
    s[good] = np.linalg.solve(G[good], b[good][..., None])[..., 0]
    return s


def refit(D, p0, d1, d2, poly, s):
    """Per-frame fit with the smeared PRF column p0 + d2 @ s_t."""
    nfr = len(D)
    f = np.full(nfr, np.nan)
    ok = np.all(np.isfinite(D), axis=1) & np.all(np.isfinite(s), axis=1)
    P = p0[None, :] + s @ d2.T                           # (nfr, npix)
    rest = np.column_stack([d1, poly])
    for t in np.flatnonzero(ok):
        A = np.column_stack([P[t], rest])
        f[t] = np.linalg.lstsq(A, D[t], rcond=None)[0][0]
    return f


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    os.makedirs(out, exist_ok=True)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    tess.reduce()
    t = np.asarray(tess.mjd, float)
    gaia = pd.read_csv(tess._catalogue_path)
    gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
    gmag = gaia['RPmag'].values + 0.3561
    ny, nx = tess.ref.shape
    pos = []
    for i in np.argsort(gmag):
        if not (np.isfinite(gmag[i]) and gmag[i] < MAG_MAX and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1):
            continue
        d = np.hypot(gx - gx[i], gy - gy[i])
        if ((d < 3.5) & (d > 0) & (gmag < gmag[i] + 2)).any():
            continue
        pos.append((float(gx[i]), float(gy[i]), float(gmag[i])))
    print(f'{len(pos)} isolated stars brighter than {MAG_MAX}', flush=True)
    t0 = time.perf_counter()
    stars = Parallel(n_jobs=8, backend='threading')(delayed(star_data)(tess, x, y) for x, y, _ in pos)
    mags = np.array([m for _, _, m in pos])
    # pass 0: fixed basis
    coeffs, As = zip(*[fit_fixed(D, p0, d1, poly) for D, (p0, d1, d2, poly) in stars])
    flux0 = np.array([c[0] for c in coeffs])
    flux = flux0.copy()
    resid = [D - (A @ c).T for (D, _), A, c in zip(stars, As, coeffs)]
    for it in range(N_ITER):
        s_all = moments_per_frame(stars, flux, resid)
        print(f'iteration {it}: moments rms sxx {np.nanstd(s_all[:, 0]):.4f} syy {np.nanstd(s_all[:, 1]):.4f} sxy {np.nanstd(s_all[:, 2]):.4f} px^2', flush=True)
        new = []
        for k, (D, (p0, d1, d2, poly)) in enumerate(stars):
            f = refit(D, p0, d1, d2, poly, s_all)
            new.append(f)
            A_t = None
        flux = np.array(new)
        # residuals with the smeared model for the next moment estimate
        resid = []
        for k, (D, (p0, d1, d2, poly)) in enumerate(stars):
            P = p0[None, :] + s_all @ d2.T
            rest = np.column_stack([d1, poly])
            r = np.full_like(D, np.nan)
            for tt in np.flatnonzero(np.all(np.isfinite(D), axis=1) & np.all(np.isfinite(s_all), axis=1)):
                A = np.column_stack([P[tt], rest])
                r[tt] = D[tt] - A @ np.linalg.lstsq(A, D[tt], rcond=None)[0]
            resid.append(r)
    # leave-one-out evaluation: moments without the star, refit the star
    rows = []
    R0 = np.array([detrend(t, f) for f in flux0])
    good = np.all(np.isfinite(R0), axis=0)
    for k, (D, (p0, d1, d2, poly)) in enumerate(stars):
        s_k = moments_per_frame(stars, flux, resid, exclude=k)
        f_loo = refit(D, p0, d1, d2, poly, s_k)
        others = np.delete(np.arange(len(stars)), k)
        cm = np.median(R0[others][:, good] / np.std(R0[others][:, good], axis=1)[:, None], axis=0)
        B = np.column_stack([cm, np.ones(good.sum())])
        r_ct = R0[k][good] - B @ np.linalg.lstsq(B, R0[k][good], rcond=None)[0]
        # cotrending on top of the moment-corrected curve
        Rk = detrend(t, f_loo)
        gk = good & np.isfinite(Rk)
        r_both = Rk[gk] - np.column_stack([cm[gk[good]], np.ones(gk.sum())]) @ np.linalg.lstsq(
            np.column_stack([cm[gk[good]], np.ones(gk.sum())]), Rk[gk], rcond=None)[0]
        rows.append(dict(mag=mags[k], raw=precision(t, flux0[k]), moments=precision(t, f_loo),
                         cotrend=precision(t[good], 1 + r_ct), moments_cotrend=precision(t[gk], 1 + r_both)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'e11_stars.csv'), index=False)
    np.savez(os.path.join(out, 'e11_moments.npz'), t=t, s=s_all)
    print(f'done in {time.perf_counter() - t0:.0f}s', flush=True)
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13.5), (13.5, 14)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s):
            print(f'  T {lo}-{hi}: n={len(s)} raw {np.nanmedian(s.raw):.0f} | moments {np.nanmedian(s.moments):.0f} | cotrend {np.nanmedian(s.cotrend):.0f}'
                  f' | moments+cotrend {np.nanmedian(s.moments_cotrend):.0f} ppm', flush=True)
