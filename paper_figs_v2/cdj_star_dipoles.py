"""Per-star residual alignment error (late minus early orbit 1) across the SN 2020cdj field."""
import os
import numpy as np
import sep
import tessreduce as tr
from cdj_alignment_test import OUT

obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
r = tr.tessreduce(obs_list=obs, plot=False, verbose=0)
t, d = r.mjd, r.flux
o1 = (t < 58883) & np.isfinite(d).all(axis=(1, 2))
dm = np.nanmedian(d[o1 & (t > 58880)], 0) - np.nanmedian(d[o1 & (t < 58873)], 0)
sub = np.ascontiguousarray(r.ref, dtype=np.float64)
sub = sub - sep.Background(sub)
src = sep.extract(sub, 5.0, minarea=5)
src = src[(src['flag'] == 0) & (src['x'] > 4) & (src['x'] < 85) & (src['y'] > 4) & (src['y'] < 85) & (src['peak'] < 0.7 * sub.max())]
gy, gx = np.gradient(sub)
rows = []
for s in src:
    xi, yi = int(round(s['x'])), int(round(s['y']))
    sl = (slice(yi - 2, yi + 3), slice(xi - 2, xi + 3))
    # least-squares shift error: dm ~ -(ex * dI/dx + ey * dI/dy)
    A = np.c_[gx[sl].ravel(), gy[sl].ravel()]
    e, *_ = np.linalg.lstsq(A, -dm[sl].ravel(), rcond=None)
    rows.append([s['x'], s['y'], sub[sl].sum(), e[0], e[1]])
rows = np.array(rows)
np.save(os.path.join(OUT, 'star_shift_errors.npy'), rows)
bright = rows[:, 2] > np.percentile(rows[:, 2], 30)
R = rows[bright]
A = np.c_[np.ones(len(R)), R[:, 0] - 45, R[:, 1] - 45]
cx, *_ = np.linalg.lstsq(A, R[:, 3], rcond=None)
cy, *_ = np.linalg.lstsq(A, R[:, 4], rcond=None)
print(f'{len(R)} stars. column-shift error = {cx[0]:+.4f} {cx[1]:+.5f}*(x-45) {cx[2]:+.5f}*(y-45) px')
print(f'               row-shift error = {cy[0]:+.4f} {cy[1]:+.5f}*(x-45) {cy[2]:+.5f}*(y-45) px')
print(f'median star errors: col {np.median(R[:,3]):+.4f} row {np.median(R[:,4]):+.4f}; SNR^2-weighted col {np.average(R[:,3], weights=R[:,2]**2):+.4f}')
tgt = (slice(43, 48), slice(43, 48))
e, *_ = np.linalg.lstsq(np.c_[gx[tgt].ravel(), gy[tgt].ravel()], -dm[tgt].ravel(), rcond=None)
print(f'target region implied error: col {e[0]:+.4f} row {e[1]:+.4f} px')
