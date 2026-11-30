"""E1: does resampling the science frames (order-5 spline shift before photometry) cost precision?

The pipeline aligns every frame to the reference by spline interpolation and fits a fixed-position PRF scene to the
aligned cube. Here the same scene model (target PRF + PRF derivatives + 2nd-order polynomial background, no
neighbours) is fitted three ways to isolated stars of a reduced cutout, using the pipeline's own shifts, reference and
pass-2 background, so only the treatment of the pixels differs:

  aligned   fixed-position fit on the aligned cube with the reference added back (what diff_lc(diff=False) does)
  direct    per-frame fit on the raw frame (flux_raw/qe) minus the pass-2 background shifted back to the raw frame,
            with the PRF placed at the star's per-frame position: the science pixels are never interpolated
  refshift  per-frame fit on raw minus (reference + background) shifted to the raw frame: difference photometry
            where only the low-noise reference is resampled

and the same for empty positions (false-flux scatter, aligned vs refshift). Precision = 1-h scatter after a 12-h
running median (eval_reduction.precision).

usage: python3 -u e1_no_resampling.py <tpf.fits> <label> <variant>
writes data/benchmark/eval/<label>/<variant>/e1_stars.csv, e1_empty.csv, e1.pdf
"""
import io
import os
import sys
import time
import contextlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import precision, robust_std, empty_positions, EDGE, VEC  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402

SIZE = 9
MAG_MAX = 14.0


def prf_for(tess, x, y):
    col = int(np.clip(tess.column - int(tess.size // 2) + int(round(x)) + 45, 45, 2090))
    row = int(np.clip(tess.row - int(tess.size // 2) + int(round(y)) + 1, 10, 2040))
    return sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)


def basis(prf, dx, dy):
    A, _ = sp.build_design_matrix(prf, (SIZE - 1) / 2, (dx, dy), [], SIZE, poly_order=2, include_psf_derivatives=True)
    return A


def stamp(cube, xi, yi):
    h = SIZE // 2
    return cube[:, yi - h:yi + h + 1, xi - h:xi + h + 1].reshape(len(cube), -1)


def fit_fixed(D, A):
    ok = np.all(np.isfinite(D), axis=1)
    f = np.full(len(D), np.nan)
    if ok.sum() > 0:
        f[ok] = np.linalg.lstsq(A, D[ok].T, rcond=None)[0][0]
    return f


def fit_perframe(cube, prf, x_t, y_t):
    """PRF at the per-frame position (x_t, y_t) in the cube's own pixel frame; stamp re-centred each frame."""
    n = len(cube)
    f = np.full(n, np.nan)
    ny, nx = cube.shape[1:]
    h = SIZE // 2
    for t in range(n):
        if not (np.isfinite(x_t[t]) and np.isfinite(y_t[t])):
            continue
        xi, yi = int(round(x_t[t])), int(round(y_t[t]))
        if not (h <= xi < nx - h and h <= yi < ny - h):
            continue
        d = cube[t, yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()
        if not np.all(np.isfinite(d)):
            continue
        A = basis(prf, x_t[t] - xi, y_t[t] - yi)
        f[t] = np.linalg.lstsq(A, d, rcond=None)[0][0]
    return f


def one_star(tess, raw, bkg_back, ref_back, S, x, y, mag, prf):
    xi, yi = int(round(x)), int(round(y))
    ref_c = tess.ref[yi - SIZE // 2:yi + SIZE // 2 + 1, xi - SIZE // 2:xi + SIZE // 2 + 1].ravel()
    D = stamp(tess.flux, xi, yi) + ref_c
    A = basis(prf, x - xi, y - yi)
    f_al = fit_fixed(D, A)
    xt, yt = x - S[:, 1], y - S[:, 0]
    f_di = fit_perframe(raw - bkg_back, prf, xt, yt)
    f_rs = fit_perframe(raw - ref_back - bkg_back, prf, xt, yt)
    f_rs = f_rs + np.nanmedian(f_di - f_rs)
    t = np.asarray(tess.mjd, float)
    return dict(x=x, y=y, mag=mag, aligned=precision(t, f_al), direct=precision(t, f_di), refshift=precision(t, f_rs),
                flux=float(np.nanmedian(f_al)))


def one_empty(tess, raw, bkg_back, ref_back, S, x, y, prf, dt):
    xi, yi = int(round(x)), int(round(y))
    D = stamp(tess.flux, xi, yi)
    f_al = fit_fixed(D, basis(prf, x - xi, y - yi))
    f_rs = fit_perframe(raw - ref_back - bkg_back, prf, x - S[:, 1], y - S[:, 0])
    out = dict(x=x, y=y)
    for k, f in (('aligned', f_al), ('refshift', f_rs)):
        ok = np.isfinite(f)
        from scipy.ndimage import median_filter
        slow = median_filter(f[ok], size=max(int(round(0.25 / dt)) | 1, 3), mode='nearest')
        out[k + '_fast'] = robust_std(f[ok])
        out[k + '_slow'] = robust_std(slow)
    return out


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    os.makedirs(out, exist_ok=True)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default',
                         vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce()
    print(f'reduction {time.perf_counter() - t0:.0f}s', flush=True)

    S = np.asarray(tess.shift, float)
    S[~np.isfinite(S)] = 0
    raw = np.asarray(tess.flux_raw, float) / tess.qe
    bad = np.nansum(tess.flux_raw, axis=(1, 2)) == 0
    raw[bad] = np.nan
    ref = np.nan_to_num(np.asarray(tess.ref, float))
    t0 = time.perf_counter()
    # inverse of the alignment: shift the reference and the pass-2 background into each raw frame
    ref_back = np.array(Parallel(n_jobs=8, backend='threading')(
        delayed(nd_shift)(ref, [-S[t, 0], -S[t, 1]], mode='nearest', order=5) for t in range(len(raw))))
    bkg_back = np.array(Parallel(n_jobs=8, backend='threading')(
        delayed(nd_shift)(np.nan_to_num(tess.bkg[t]), [-S[t, 0], -S[t, 1]], mode='nearest', order=5) for t in range(len(raw))))
    print(f'reference and background shifted back in {time.perf_counter() - t0:.0f}s', flush=True)
    dt = float(np.nanmedian(np.diff(tess.mjd)))

    gaia = pd.read_csv(tess._catalogue_path)
    gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
    gmag = gaia['RPmag'].values + 0.3561
    ny, nx = tess.ref.shape
    stars = []
    for i in np.argsort(gmag):
        if not (np.isfinite(gmag[i]) and gmag[i] < MAG_MAX):
            continue
        if not (EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1):
            continue
        d = np.hypot(gx - gx[i], gy - gy[i])
        near = (d < 4.5) & (d > 0) & (gmag < gmag[i] + 3)
        if near.any():
            continue
        stars.append((float(gx[i]), float(gy[i]), float(gmag[i])))
    print(f'{len(stars)} isolated stars brighter than {MAG_MAX}', flush=True)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=8, backend='threading')(
        delayed(one_star)(tess, raw, bkg_back, ref_back, S, x, y, m, prf_for(tess, x, y)) for x, y, m in stars)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'e1_stars.csv'), index=False)
    print(f'stars done in {time.perf_counter() - t0:.0f}s', flush=True)
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 14)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s):
            print(f'  T {lo}-{hi}: n={len(s)} aligned {np.nanmedian(s.aligned):.0f}  direct {np.nanmedian(s.direct):.0f}'
                  f'  refshift {np.nanmedian(s.refshift):.0f} ppm  (direct/aligned {np.nanmedian(s.direct / s.aligned):.3f},'
                  f' refshift/aligned {np.nanmedian(s.refshift / s.aligned):.3f})', flush=True)

    pos = empty_positions(tess, gaia)
    rows = Parallel(n_jobs=8, backend='threading')(
        delayed(one_empty)(tess, raw, bkg_back, ref_back, S, x, y, prf_for(tess, x, y), dt) for x, y in pos)
    de = pd.DataFrame(rows)
    de.to_csv(os.path.join(out, 'e1_empty.csv'), index=False)
    print(f'empty positions ({len(de)}): fast aligned {np.nanmedian(de.aligned_fast):.2f} refshift {np.nanmedian(de.refshift_fast):.2f}'
          f' counts; slow aligned {np.nanmedian(de.aligned_slow):.2f} refshift {np.nanmedian(de.refshift_slow):.2f} counts', flush=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    for k, c in (('aligned', 'k'), ('direct', 'C1'), ('refshift', 'C0')):
        ax.plot(df.mag, df[k], 'o', ms=3, color=c, label=k, alpha=0.7)
    ax.set_yscale('log')
    ax.set_xlabel('Gaia $G_{RP}$ (AB)')
    ax.set_ylabel('1-h precision (ppm)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'e1.pdf'))
    os.system(f"open {os.path.join(out, 'e1.pdf')}")
