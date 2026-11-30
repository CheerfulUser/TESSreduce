"""E16b: the model PRF over-predicts the resampling bias of real stars (its bias range is 2-3x the observed drift).
Fit one field-wide scale alpha: each bright star's slow normalised flux regressed on (bias_t - 1); the median alpha
over bright stars is applied to every star as f / (1 + alpha (bias_t - 1)). Day-scale rms before/after."""
import os, sys, numpy as np, pandas as pd
from scipy.ndimage import median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e16_resampling_correction import resampling_bias, slow_rms
from fields import FIELDS
import tessreduce as tr
from tessreduce import scene_photom as sp
for label in sys.argv[1:]:
    out = f'../data/benchmark/eval/{label}/weighted2'
    tess = tr.tessreduce(tpf=FIELDS[label]['tpf'], plot=False, verbose=0, reduce=False); n = tess.size
    prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, int(np.clip(tess.column - n // 2 + n // 2 + 45, 45, 2090)), int(np.clip(tess.row - n // 2 + n // 2 + 1, 10, 2040)), tess._prf_path)
    z = np.load(f'{out}/lcs.npz'); t, F, mag, X, Y, S = z['t'], z['flux'].astype(float), z['mag'], z['x'], z['y'], np.nan_to_num(z['shift'])
    w = max(int(round(0.5 / np.nanmedian(np.diff(t)))) | 1, 3)
    B, alphas, keep = [], [], []
    for k in range(len(F)):
        if np.isfinite(F[k]).sum() < 0.8 * len(t): B.append(None); continue
        b = resampling_bias(prf, X[k] - round(X[k]), Y[k] - round(Y[k]), S); B.append(b)
        ok = np.isfinite(F[k]); fn = F[k][ok] / np.nanmedian(F[k][ok]); sl = median_filter(fn, w, mode='nearest')
        A = np.column_stack([b[ok] - 1, np.ones(ok.sum())]); a = np.linalg.lstsq(A, sl, rcond=None)[0][0]
        if mag[k] < 12.5: alphas.append(a)
    alpha = float(np.median(alphas)); print(f'{label}: field alpha (median over {len(alphas)} stars T<12.5) = {alpha:+.3f} (IQR {np.percentile(alphas, 25):+.3f}..{np.percentile(alphas, 75):+.3f})')
    rows = []
    for k in range(len(F)):
        if B[k] is None: continue
        rows.append(dict(mag=mag[k], before=slow_rms(t, F[k]), after=slow_rms(t, F[k] / (1 + alpha * (B[k] - 1)))))
    df = pd.DataFrame(rows)
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15.5)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s): print(f'   T {lo:4.1f}-{hi:4.1f} n={len(s):3d}: {np.median(s.before):6.0f} -> {np.median(s.after):6.0f} ppm; improved for {np.mean(s.after < s.before) * 100:.0f} %')
