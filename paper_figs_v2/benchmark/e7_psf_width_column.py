"""E7: is the fast multiplicative common mode (E4/E6) a per-frame PSF width change?

A fixed PRF model with first-derivative columns absorbs a per-frame position error but not a change of the PSF
width (jitter smearing within the 10-min co-add, focus). A width change at fixed model trades flux into the
residual, the same fraction for every star: a multiplicative, frame-to-frame common mode. Test: refit the E4 stars on
the aligned cube with the standard scene basis and with one extra column, the PRF Laplacian (d2/dx2 + d2/dy2, a
width term), and compare the 1-h precision and the common-mode variance fraction (leave-one-out median vector).

usage: python3 -u e7_psf_width_column.py <tpf.fits> <label> <variant>
"""
import io
import os
import sys
import contextlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import precision, VEC  # noqa: E402
from e4_common_mode import detrend, MAG_MAX, EDGE  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402

SIZE = 9
EPS = 0.01


def bases(prf, dx, dy):
    cent = (SIZE - 1) / 2
    A, _ = sp.build_design_matrix(prf, cent, (dx, dy), [], SIZE, poly_order=2, include_psf_derivatives=True)
    p0 = sp.prf_column(prf, cent, dx, dy, SIZE)
    dxx = (sp.prf_column(prf, cent, dx + EPS, dy, SIZE) + sp.prf_column(prf, cent, dx - EPS, dy, SIZE) - 2 * p0) / EPS ** 2
    dyy = (sp.prf_column(prf, cent, dx, dy + EPS, SIZE) + sp.prf_column(prf, cent, dx, dy - EPS, SIZE) - 2 * p0) / EPS ** 2
    dxy = (sp.prf_column(prf, cent, dx + EPS, dy + EPS, SIZE) - sp.prf_column(prf, cent, dx + EPS, dy - EPS, SIZE)
           - sp.prf_column(prf, cent, dx - EPS, dy + EPS, SIZE) + sp.prf_column(prf, cent, dx - EPS, dy - EPS, SIZE)) / (4 * EPS ** 2)
    if os.environ.get('E7_ANISO'):
        return A, np.column_stack([A, dxx, dyy, dxy])
    return A, np.column_stack([A, dxx + dyy])


def fit(D, A):
    ok = np.all(np.isfinite(D), axis=1)
    f = np.full(len(D), np.nan)
    f[ok] = np.linalg.lstsq(A, D[ok].T, rcond=None)[0][0]
    return f


def one(tess, x, y):
    xi, yi = int(round(x)), int(round(y))
    h = SIZE // 2
    col = int(np.clip(tess.column - int(tess.size // 2) + xi + 45, 45, 2090))
    row = int(np.clip(tess.row - int(tess.size // 2) + yi + 1, 10, 2040))
    prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)
    D = (tess.flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1] + tess.ref[yi - h:yi + h + 1, xi - h:xi + h + 1]).reshape(len(tess.flux), -1)
    A, Aw = bases(prf, x - xi, y - yi)
    return fit(D, A), fit(D, Aw)


def common_mode_gain(t, F):
    R = np.array([detrend(t, f) for f in F])
    good = np.all(np.isfinite(R), axis=0)
    R = R[:, good]
    out = []
    for k in range(len(R)):
        others = np.delete(np.arange(len(R)), k)
        cm = np.median(R[others] / np.std(R[others], axis=1)[:, None], axis=0)
        B = np.column_stack([cm, np.ones_like(cm)])
        r = R[k] - B @ np.linalg.lstsq(B, R[k], rcond=None)[0]
        out.append((precision(t[good], 1 + R[k]), precision(t[good], 1 + r), 1 - np.var(r) / np.var(R[k])))
    return np.array(out)


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default',
                         vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce()
    t = np.asarray(tess.mjd, float)
    gaia = pd.read_csv(tess._catalogue_path)
    gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
    gmag = gaia['RPmag'].values + 0.3561
    ny, nx = tess.ref.shape
    stars = []
    for i in np.argsort(gmag):
        if not (np.isfinite(gmag[i]) and gmag[i] < MAG_MAX and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1):
            continue
        d = np.hypot(gx - gx[i], gy - gy[i])
        if ((d < 3.5) & (d > 0) & (gmag < gmag[i] + 2)).any():
            continue
        stars.append((float(gx[i]), float(gy[i]), float(gmag[i])))
    res = Parallel(n_jobs=8, backend='threading')(delayed(one)(tess, x, y) for x, y, _ in stars)
    F0 = np.array([r[0] for r in res])
    F1 = np.array([r[1] for r in res])
    mags = np.array([m for _, _, m in stars])
    g0 = common_mode_gain(t, F0)
    g1 = common_mode_gain(t, F1)
    df = pd.DataFrame(dict(mag=mags, prec_std=g0[:, 0], prec_std_cm=g0[:, 1], var_std=g0[:, 2],
                           prec_width=g1[:, 0], prec_width_cm=g1[:, 1], var_width=g1[:, 2]))
    df.to_csv(os.path.join(out, 'e7_stars.csv'), index=False)
    print(f'{len(stars)} stars')
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13.5), (13.5, 14)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s):
            print(f'  T {lo}-{hi}: n={len(s)} standard {np.nanmedian(s.prec_std):.0f} ppm (cm removed {np.nanmedian(s.prec_std_cm):.0f}, '
                  f'var {np.nanmedian(s.var_std):.2f}) | + width column {np.nanmedian(s.prec_width):.0f} ppm '
                  f'(cm removed {np.nanmedian(s.prec_width_cm):.0f}, var {np.nanmedian(s.var_width):.2f})', flush=True)
