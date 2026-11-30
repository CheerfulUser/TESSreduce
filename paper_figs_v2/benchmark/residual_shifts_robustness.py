"""residual_shifts on the crowded TOI-519 cut (10.6k frames): brightest-200 batched solve (2.1.0) vs uncapped vs a
random-200 subset, and the time of the batched solve vs one lstsq per frame in joblib chunks (the PR 51 scheme)."""
import sys, io, contextlib, time, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, reduce_quiet
from fields import FIELDS
from joblib import Parallel, delayed
from scipy.ndimage import maximum_filter
tess = make_tess(FIELDS['toi519']['tpf'], 'toi519', {}); reduce_quiet(tess)
tess.flux = tess._flux_nokernel.astype(float) if getattr(tess, '_flux_nokernel', None) is not None else tess.flux
def chunk_solve(A, frames):
    out = np.full((len(frames), 2), np.nan)
    for i, d in enumerate(frames):
        f = np.isfinite(d)
        if f.sum() > 10 * (A.shape[1] - 2): out[i] = np.linalg.lstsq(A[f], d[f], rcond=None)[0][:2]
    return out
ref = np.nan_to_num(tess.ref); ys, xs = np.where((ref == maximum_filter(ref, 7)) & (ref > 500)); print(f'qualifying peaks: {len(ys)} (above 0.7 max: {(ref[ys, xs] >= 0.7 * ref.max()).sum()})')
t0 = time.perf_counter(); e_b = tess.residual_shifts(); tb = time.perf_counter() - t0
t0 = time.perf_counter(); e_all = tess.residual_shifts(max_sources=None); ta = time.perf_counter() - t0
# random-200 subset (PR 51 selection) through the same batched solver
import tessreduce.tessreduce as _m
rng = np.random.default_rng(0)
gy, gx = np.gradient(ref); tx, ty = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
ok = (ys > 4) & (xs > 4) & (ys < ref.shape[0] - 5) & (xs < ref.shape[1] - 5) & (np.hypot(xs - tx, ys - ty) > 6)
yy, xx = ys[ok], xs[ok]; pick = rng.choice(len(yy), min(200, len(yy)), replace=False); yy, xx = yy[pick], xx[pick]
pix = np.zeros(ref.shape, bool); lab = np.zeros(ref.shape, int)
for k, (y, x) in enumerate(zip(yy, xx)): pix[y - 2:y + 3, x - 2:x + 3] = True; lab[y - 2:y + 3, x - 2:x + 3] = k
A = np.column_stack([-gx[pix], -gy[pix], np.eye(len(yy))[lab[pix]]]); D = np.asarray(tess.flux)[:, pix]
t0 = time.perf_counter(); e_r = np.full((len(D), 2), np.nan); full = np.isfinite(D).all(axis=1); e_r[full] = (np.linalg.pinv(A) @ D[full].T)[:2].T; tr_ = time.perf_counter() - t0
t0 = time.perf_counter(); chunks = np.array_split(np.arange(len(D)), tess.num_cores * 4); e_c = np.vstack(Parallel(n_jobs=tess.num_cores)(delayed(chunk_solve)(A, D[c]) for c in chunks)); tc = time.perf_counter() - t0
def comp(a, b): d = a - b; f = np.isfinite(d).all(axis=1); return f'median |dx,dy| {np.median(np.abs(d[f, 0])):.4f}/{np.median(np.abs(d[f, 1])):.4f} px, 99th {np.percentile(np.abs(d[f]), 99):.4f}, n {f.sum()}'
print(f'brightest-200 batched: {tb:.1f} s; uncapped batched: {ta:.1f} s; random-200 batched: {tr_:.1f} s; random-200 chunked lstsq (PR 51 scheme, {tess.num_cores} cores): {tc:.1f} s')
print('brightest-200 vs uncapped:', comp(e_b, e_all)); print('random-200 vs uncapped:  ', comp(e_r, e_all)); print('chunked vs batched (same subset):', comp(e_c, e_r))
print(f'residual rms about zero: brightest {np.nanstd(e_b):.4f}, random {np.nanstd(e_r):.4f}, uncapped {np.nanstd(e_all):.4f} px')
