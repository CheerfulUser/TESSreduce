"""SN 2020cdj: whole-image difference aligner, and the shipped aligner's shifts scaled by 0.4."""
import os
import numpy as np
import tessreduce as tr
from cdj_alignment_test import drift, OUT

obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
comp = np.load(os.path.join(OUT, 'shift_test.npz'))['comp']
runs = [('difference_aligner', dict(shift_method='difference')), ('aligner_x0.4', dict(shifts=(0.4 * comp).astype(np.float32)))]
for name, kw in runs:
    r = tr.tessreduce(obs_list=obs, plot=False, verbose=0, **kw)
    np.savez_compressed(os.path.join(OUT, f'shifts_{name}.npz'), lc=r.lc, shift=r.shift)
    s, step = drift(r.lc)
    o1 = r.mjd < 58883
    print(f'{name:20s} orbit-1 slope {s:+.3f} cts/d, step {step:+.2f}; row ptp {np.ptp(r.shift[o1, 0]):.3f} col ptp {np.ptp(r.shift[o1, 1]):.3f}', flush=True)
