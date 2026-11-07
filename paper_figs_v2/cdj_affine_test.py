"""Is the SN 2020cdj field motion rigid? Fit per-frame affine models to star centroid offsets."""
import os
import numpy as np
import sep
import tessreduce as tr
from tessreduce import sep_aligner as sa
from cdj_alignment_test import pass1_cube, drift, OUT

obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
t = pass1_cube(obs)
ref = np.ascontiguousarray(t.ref, dtype=np.float64)
sub = ref - sep.Background(ref)
src = sep.extract(sub, 5.0, minarea=5)
keep = (src['flag'] == 0) & (src['x'] > 5) & (src['x'] < 84) & (src['y'] > 5) & (src['y'] < 84) & (src['peak'] < 0.7 * sub.max())
x0, y0 = src['x'][keep], src['y'][keep]
xr, yr, _ = sep.winpos(sub, x0, y0, np.full(len(x0), 1.0))
bad = np.nansum(t.flux_raw, axis=(1, 2)) == 0
xc, yc = 45.0, 45.0
rigid = np.zeros((len(t.flux), 2)); affine = np.zeros((len(t.flux), 2)); scat = []
for i, f in enumerate(t.flux):
    if bad[i]:
        continue
    img = np.ascontiguousarray(f, dtype=np.float64)
    xw, yw, flag = sep.winpos(img - sep.Background(img), xr, yr, np.full(len(xr), 1.0))
    ok = flag == 0
    dx, dy = xw[ok] - xr[ok], yw[ok] - yr[ok]
    A = np.c_[np.ones(ok.sum()), xr[ok] - xc, yr[ok] - yc]
    cx, *_ = np.linalg.lstsq(A, dx, rcond=None); cy, *_ = np.linalg.lstsq(A, dy, rcond=None)
    rigid[i] = [-np.median(dy), -np.median(dx)]
    affine[i] = [-cy[0], -cx[0]]  # displacement at the cutout centre
    scat.append(np.r_[cx[1:], cy[1:]])
scat = np.array(scat)
o1 = (t.mjd < 58883) & ~bad
print(f'{len(xr)} stars')
print(f'ptp row: rigid {np.ptp(rigid[o1,0]):.3f}  affine-at-centre {np.ptp(affine[o1,0]):.3f}')
print(f'ptp col: rigid {np.ptp(rigid[o1,1]):.3f}  affine-at-centre {np.ptp(affine[o1,1]):.3f}')
g = scat[: o1.sum()]
print('orbit-1 range of gradient terms (px per px): dx/dx %.2e dx/dy %.2e dy/dx %.2e dy/dy %.2e' % tuple(np.ptp(g, axis=0)))
print('=> differential displacement across 45 px: %.3f px' % (45 * np.max(np.ptp(g, axis=0))))
np.save(os.path.join(OUT, 'shift_affine.npy'), affine.astype(np.float32))
r = tr.tessreduce(obs_list=obs, plot=False, verbose=0, shifts=affine.astype(np.float32))
np.savez_compressed(os.path.join(OUT, 'shifts_affine.npz'), lc=r.lc, shift=affine)
s, step = drift(r.lc)
print(f'affine-centre shift: orbit-1 slope {s:+.3f} cts/d, orbit-2 minus late orbit-1 {step:+.2f} cts')
