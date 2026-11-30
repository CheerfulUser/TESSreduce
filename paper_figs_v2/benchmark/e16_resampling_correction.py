"""E16: deterministic correction of the resampling bias of stellar light curves on the aligned cube.

For a source at sub-pixel phase (fx, fy) in the reference frame, the frame t was shifted by s_t (order-5 spline,
mode 'nearest') before the fixed-position scene fit. The same operation applied to the model PRF rendered at the
source's phase gives the amplitude the fit returns for unit flux in that frame: bias_t. Dividing the light curve by
bias_t removes the part of the day-scale drift that the resampling of an undersampled PRF causes. Tested on the
saved E15 injected constant sources (true flux known) and on the saved stellar light curves of the weighted fit.

usage: python3 e16_resampling_correction.py <label>
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.ndimage import shift as nd_shift, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from fields import FIELDS  # noqa: E402
from eval_reduction import VEC, robust_std  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402

SIZE = 9
PAD = 6


def resampling_bias(prf, fx, fy, shifts, size=SIZE, order=5, weights=None):
    """
    bias_t = amplitude fitted to the model PRF at phase (fx, fy) after shifting it by shifts[t] = [dy, dx] with
    the aligner's interpolation, relative to the unshifted amplitude. Shifts are grouped to 0.002 px so the
    expensive part runs once per distinct shift.
    """
    big = 2 * PAD + size
    c = (big - 1) / 2
    img = prf.locate(c + fx, c + fy, (big, big))
    img = img / np.nansum(img)
    cent = (size - 1) / 2
    A, _ = sp.build_design_matrix(prf, cent, (fx, fy), [], size, poly_order=2, include_psf_derivatives=True)
    if weights is not None:
        A = A * weights[:, None]
    sl = slice(PAD, PAD + size)
    key = np.round(np.asarray(shifts, float) / 0.002).astype(int)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    amp = np.full(len(uniq), np.nan)
    for k, u in enumerate(uniq):
        s = u * 0.002
        st = nd_shift(img, [s[0], s[1]], mode='nearest', order=order)[sl, sl].ravel()
        if weights is not None:
            st = st * weights
        amp[k] = np.linalg.lstsq(A, st, rcond=None)[0][0]
    a0 = np.linalg.lstsq(A, (img[sl, sl].ravel() * (weights if weights is not None else 1)), rcond=None)[0][0]
    return amp[np.asarray(inv).ravel()] / a0


def slow_rms(t, f):
    ok = np.isfinite(f)
    w = max(int(round(0.5 / np.nanmedian(np.diff(t)))) | 1, 3)
    fn = f[ok] / np.nanmedian(f[ok])
    return 1e6 * np.std(median_filter(fn, size=w, mode='nearest'))


if __name__ == '__main__':
    label = sys.argv[1]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label)
    tess = tr.tessreduce(tpf=FIELDS[label]['tpf'], plot=False, verbose=0, reduce=False)
    nx = ny = tess.size
    prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, int(np.clip(tess.column - tess.size // 2 + nx // 2 + 45, 45, 2090)),
                        int(np.clip(tess.row - tess.size // 2 + ny // 2 + 1, 10, 2040)), tess._prf_path)
    # 1. injected constant sources of E15 (pipeline flux on the aligned cube) if available
    p15 = os.path.join(out, 'weighted', 'e15_series.npz')
    if os.path.exists(p15):
        z = np.load(p15)
        t, S = z['t'], z['shift']
        print('injected constant sources (E15): pipeline slow rms -> corrected')
        for k in z.files:
            if not k.startswith('inj_'):
                continue
            _, fl, xi, yi = k.split('_')
            x, y = float(xi) + 0.3, float(yi) - 0.2            # positions used by E15 (grid + 0.3, -0.2)
            f = z[k][0]
            b = resampling_bias(prf, x - round(x), y - round(y), S)
            print(f'   {fl:>6s} counts at ({x:.1f},{y:.1f}): {slow_rms(t, f):7.0f} -> {slow_rms(t, f / b):7.0f} ppm   (bias range {1e6 * (b.max() - b.min()):.0f} ppm)')
    # 2. real stars of the weighted fit
    z = np.load(os.path.join(out, 'weighted2', 'lcs.npz'))
    t, F, mag, X, Y, S = z['t'], z['flux'].astype(float), z['mag'], z['x'], z['y'], z['shift']
    S = np.nan_to_num(S)
    rows = []
    for k in range(len(F)):
        if np.isfinite(F[k]).sum() < 0.8 * len(t):
            continue
        b = resampling_bias(prf, X[k] - round(X[k]), Y[k] - round(Y[k]), S)
        rows.append(dict(mag=mag[k], before=slow_rms(t, F[k]), after=slow_rms(t, F[k] / b), bias_range=1e6 * (b.max() - b.min())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'weighted2', 'e16_stars.csv'), index=False)
    print(f'real stars ({label}): day-scale rms before -> after the resampling correction; median predicted bias range')
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15.5)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s):
            print(f'   T {lo:4.1f}-{hi:4.1f} n={len(s):3d}: {np.median(s.before):6.0f} -> {np.median(s.after):6.0f} ppm; bias range {np.median(s.bias_range):.0f} ppm; '
                  f'improved for {np.mean(s.after < s.before) * 100:.0f} %')
    print(f'shift range this sector: dx {S[:, 1].min():+.3f}..{S[:, 1].max():+.3f}, dy {S[:, 0].min():+.3f}..{S[:, 0].max():+.3f} px')
