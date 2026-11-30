"""Independent SN 2020cdj shift measurement from SEP windowed centroids of the aligner's stars."""
import os
import numpy as np
import sep
import tessreduce as tr
from tessreduce import sep_aligner as sa
from cdj_alignment_test import pass1_cube, drift, OUT

obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
t = pass1_cube(obs)
al = sa.SepAligner.from_tessreduce(t)
p = al._params
ri, _ = sa._select_stars(al._src_ref, al._src_ref, al._sub_ref, al._sub_ref, sat_frac=al.sat_frac,
                         ell_max=al.ell_max, var_thresh=al.var_thresh, match_radius=p['match_radius'],
                         edge_margin=al.edge_margin, pixel_mask=al._pixel_mask)
x0, y0 = al._src_ref['x'][ri], al._src_ref['y'][ri]
ref = np.ascontiguousarray(t.ref, dtype=np.float64)
xr, yr, _ = sep.winpos(ref - sep.Background(ref), x0, y0, np.full(len(ri), 1.0))
shift = np.zeros((len(t.flux), 2), dtype=np.float32)
bad = np.nansum(t.flux_raw, axis=(1, 2)) == 0
for i, f in enumerate(t.flux):
    if bad[i]:
        continue
    img = np.ascontiguousarray(f, dtype=np.float64)
    xw, yw, flag = sep.winpos(img - sep.Background(img), xr, yr, np.full(len(ri), 1.0))
    ok = flag == 0
    shift[i] = [-np.median(yw[ok] - yr[ok]), -np.median(xw[ok] - xr[ok])]
comp = np.load(os.path.join(OUT, 'shift_test.npz'))['comp']
print(f'{len(ri)} stars; ptp row centroid {np.ptp(shift[~bad, 0]):.3f} vs aligner {np.ptp(comp[~bad, 0]):.3f}; '
      f'ptp col {np.ptp(shift[~bad, 1]):.3f} vs {np.ptp(comp[~bad, 1]):.3f}')
o1 = (t.mjd < 58883) & ~bad
print('orbit-1 regression aligner = a + b*centroid: row b=%.2f col b=%.2f' % (
      np.polyfit(shift[o1, 0], comp[o1, 0], 1)[0], np.polyfit(shift[o1, 1], comp[o1, 1], 1)[0]))
np.save(os.path.join(OUT, 'shift_centroid.npy'), shift)
r = tr.tessreduce(obs_list=obs, plot=False, verbose=0, shifts=shift)
np.savez_compressed(os.path.join(OUT, 'shifts_centroid.npz'), lc=r.lc, shift=shift)
s, step = drift(r.lc)
print(f'centroid     orbit-1 slope {s:+.3f} cts/d, orbit-2 minus late orbit-1 {step:+.2f} cts')
