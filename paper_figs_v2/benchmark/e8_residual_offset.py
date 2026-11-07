"""E8: is the fast multiplicative common mode (E4/E6) driven by the residual alignment error?

The scene basis has free PRF-derivative amplitudes per frame; (a_x, a_y) / flux is each star's residual position
offset in that frame, and the median over the isolated stars is the field's residual offset d_t left by the aligner.
The common-mode vector (leave-one-out median residual) is correlated with d_t, |d_t| and d_t^2, and the gain from
regressing each star on (d_t, d_t^2) is compared with the gain from the common-mode vector itself.

usage: python3 -u e8_residual_offset.py <tpf.fits> <label> <variant>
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


def one(tess, x, y):
    xi, yi = int(round(x)), int(round(y))
    h = SIZE // 2
    col = int(np.clip(tess.column - int(tess.size // 2) + xi + 45, 45, 2090))
    row = int(np.clip(tess.row - int(tess.size // 2) + yi + 1, 10, 2040))
    prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)
    A, _ = sp.build_design_matrix(prf, (SIZE - 1) / 2, (x - xi, y - yi), [], SIZE, poly_order=2, include_psf_derivatives=True)
    D = (tess.flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1] + tess.ref[yi - h:yi + h + 1, xi - h:xi + h + 1]).reshape(len(tess.flux), -1)
    ok = np.all(np.isfinite(D), axis=1)
    c = np.full((3, len(D)), np.nan)
    c[:, ok] = np.linalg.lstsq(A, D[ok].T, rcond=None)[0][:3]
    return c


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
    C = np.array(Parallel(n_jobs=8, backend='threading')(delayed(one)(tess, x, y) for x, y, _ in stars))  # (n, 3, T)
    mags = np.array([m for _, _, m in stars])
    F = C[:, 0]
    off = C[:, 1:3] / C[:, 0][:, None, :]                  # per-star residual offset (x, y) per frame, px
    bright = mags < 12
    d_t = np.nanmedian(off[bright], axis=0)                # field residual offset per frame
    R = np.array([detrend(t, f) for f in F])
    good = np.all(np.isfinite(R), axis=0) & np.all(np.isfinite(d_t), axis=0)
    R, d_t, tt = R[:, good], d_t[:, good], t[good]
    print(f'{len(stars)} stars; field residual offset rms: dx {np.std(d_t[0]):.4f} px, dy {np.std(d_t[1]):.4f} px', flush=True)
    cm = np.median(R / np.std(R, axis=1)[:, None], axis=0)
    for name, v in (('dx', d_t[0]), ('dy', d_t[1]), ('|d|', np.hypot(*d_t)), ('dx^2', d_t[0] ** 2), ('dy^2', d_t[1] ** 2)):
        print(f'  corr(common mode, {name}) = {np.corrcoef(cm, v)[0, 1]:+.3f}', flush=True)
    J = np.column_stack([d_t[0], d_t[1], d_t[0] ** 2, d_t[1] ** 2, d_t[0] * d_t[1], np.ones(len(tt))])
    rows = []
    for k in range(len(R)):
        others = np.delete(np.arange(len(R)), k)
        cmk = np.median(R[others] / np.std(R[others], axis=1)[:, None], axis=0)
        B = np.column_stack([cmk, np.ones_like(cmk)])
        r_cm = R[k] - B @ np.linalg.lstsq(B, R[k], rcond=None)[0]
        r_off = R[k] - J @ np.linalg.lstsq(J, R[k], rcond=None)[0]
        rows.append(dict(mag=mags[k], precision=precision(tt, 1 + R[k]), precision_cm=precision(tt, 1 + r_cm),
                         precision_offset=precision(tt, 1 + r_off), var_cm=1 - np.var(r_cm) / np.var(R[k]),
                         var_offset=1 - np.var(r_off) / np.var(R[k])))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'e8_stars.csv'), index=False)
    np.savez(os.path.join(out, 'e8_vectors.npz'), t=tt, cm=cm, d_t=d_t, mags=mags)
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13.5)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s):
            print(f'  T {lo}-{hi}: n={len(s)} precision {np.nanmedian(s.precision):.0f} -> common mode {np.nanmedian(s.precision_cm):.0f} '
                  f'(var {np.nanmedian(s.var_cm):.2f}) | residual offset {np.nanmedian(s.precision_offset):.0f} ppm (var {np.nanmedian(s.var_offset):.2f})', flush=True)
