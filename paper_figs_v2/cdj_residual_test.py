"""SN 2020cdj: is the orbit-1 drift a dipole (misalignment) or symmetric (PSF breathing)? Also stellar aperture drift."""
import os
import numpy as np
import sep
import tessreduce as tr
from cdj_alignment_test import OUT

obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
r = tr.tessreduce(obs_list=obs, plot=False, verbose=0)
t, d, ref = r.mjd, r.flux, r.ref
o1 = (t < 58883) & np.isfinite(d).all(axis=(1, 2))
early = o1 & (t < 58873)
late = o1 & (t > 58880)
x, y = 45, 45
cut = lambda a: a[y - 7:y + 8, x - 7:x + 8]
np.savez(os.path.join(OUT, 'residual_maps.npz'), early=cut(np.nanmedian(d[early], 0)),
         late=cut(np.nanmedian(d[late], 0)), ref=cut(ref))
dm = cut(np.nanmedian(d[late], 0) - np.nanmedian(d[early], 0))
yy, xx = np.mgrid[-7:8, -7:8]
print('late-early at target: 3x3 sum %.2f; x-dipole %.2f; y-dipole %.2f; ring(r=2-3) mean %.3f' % (
      dm[6:9, 6:9].sum(), (dm * xx)[5:10, 5:10].sum(), (dm * yy)[5:10, 5:10].sum(), dm[(np.hypot(xx, yy) >= 2) & (np.hypot(xx, yy) < 3.5)].mean()))
print('ref 3x3 at target %.1f counts' % cut(ref)[6:9, 6:9].sum())

sub = np.ascontiguousarray(ref, dtype=np.float64)
sub = sub - sep.Background(sub)
src = sep.extract(sub, 10.0, minarea=5)
src = src[(src['flag'] == 0) & (src['x'] > 6) & (src['x'] < 83) & (src['y'] > 6) & (src['y'] < 83) & (src['peak'] < 0.7 * sub.max())]
fr = []
for s in src:
    xi, yi = int(round(s['x'])), int(round(s['y']))
    if abs(xi - x) < 6 and abs(yi - y) < 6:
        continue
    ap = d[:, yi - 1:yi + 2, xi - 1:xi + 2].sum(axis=(1, 2))
    f0 = sub[yi - 1:yi + 2, xi - 1:xi + 2].sum()
    c = np.polyfit(t[o1], ap[o1], 1)
    fr.append([f0, c[0] * 13 / f0])
fr = np.array(fr)
print(f'{len(fr)} stars: orbit-1 3x3 aperture drift over 13 d as fraction of star flux: median {np.median(fr[:,1]):+.4f}, '
      f'robust std {1.4826*np.median(np.abs(fr[:,1]-np.median(fr[:,1]))):.4f}')
