"""E6: is the common mode of E4 a single multiplicative flux-scale vector, and how much does removing it help?

From the saved E4 residuals (12-h-detrended fractional light curves of the isolated stars): the common-mode vector
is the per-frame median of the other stars' residuals (leave-one-out), each star is fitted against it with one free
scale, and the 1-h precision is recomputed. A multiplicative effect (throughput / PRF-fraction change per frame)
gives a fitted scale near 1 for every star regardless of magnitude; a background-like additive effect gives a scale
falling with flux. Also reports the timescale content of the vector.

usage: python3 e6_common_mode_vector.py <label> <variant>
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_reduction import precision  # noqa: E402

label, variant = sys.argv[1:3]
out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
z = np.load(os.path.join(out, 'e4_pcs.npz'))
t, R, mags = z['t'], z['R'], z['mags']
stars = pd.read_csv(os.path.join(out, 'e4_stars.csv'))
flux = stars.flux.values
n = len(R)

rows = []
cm_all = np.median(R / np.std(R, axis=1)[:, None], axis=0)
for k in range(n):
    others = np.delete(np.arange(n), k)
    cm = np.median(R[others] / np.std(R[others], axis=1)[:, None], axis=0)   # unit-scatter stars, robust
    cm_ppm = np.median(R[others], axis=0)                                       # fractional, unscaled
    B = np.column_stack([cm, np.ones_like(cm)])
    a = np.linalg.lstsq(B, R[k], rcond=None)[0]
    r1 = R[k] - B @ a
    B2 = np.column_stack([cm_ppm, np.ones_like(cm)])
    a2 = np.linalg.lstsq(B2, R[k], rcond=None)[0]
    r2 = R[k] - B2 @ a2
    rows.append(dict(mag=mags[k], flux=flux[k], precision=precision(t, 1 + R[k]), precision_cm=precision(t, 1 + r1),
                     precision_cm_frac=precision(t, 1 + r2), scale_frac=a2[0], var_frac=1 - np.var(r1) / np.var(R[k])))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(out, 'e6_stars.csv'), index=False)
for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13.5), (13.5, 14)):
    s = df[(df.mag >= lo) & (df.mag < hi)]
    if len(s):
        print(f'  T {lo}-{hi}: n={len(s)} precision {np.nanmedian(s.precision):.0f} -> common-mode vector '
              f'{np.nanmedian(s.precision_cm):.0f} ppm (fractional vector, fitted scale {np.nanmedian(s.scale_frac):.2f} '
              f'[{np.nanmin(s.scale_frac):.2f}-{np.nanmax(s.scale_frac):.2f}]: {np.nanmedian(s.precision_cm_frac):.0f} ppm; '
              f'variance removed {np.nanmedian(s.var_frac):.2f})')
# timescale content of the common-mode vector
dt = np.median(np.diff(t))
w3 = max(int(round(0.125 / dt)) | 1, 3)
slow = median_filter(cm_all, size=w3, mode='nearest')
print(f'common-mode vector: rms {np.std(cm_all):.3f} (unit-scatter stars); fraction of its variance on >3 h timescales '
      f'{np.var(slow) / np.var(cm_all):.2f}; lag-1 autocorrelation {np.corrcoef(cm_all[:-1], cm_all[1:])[0, 1]:+.2f}')
gaps = np.flatnonzero(np.diff(t) > 0.5)
segs = np.split(np.arange(len(t)), gaps + 1)
print('per-orbit rms of the vector:', [round(float(np.std(cm_all[s])), 3) for s in segs if len(s) > 50])
