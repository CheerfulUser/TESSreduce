"""Serial cProfile of a reduction on a frame subset, so the per-frame worker functions show up with their
own tottime (the parallel profile only sees the main process waiting on loky workers).

usage: python3 -u profile_serial.py <tpf.fits> <label> [n_frames]
writes data/benchmark/profile_serial_<label>.prof / .txt
"""
import cProfile
import os
import pstats
import sys
import io
import contextlib

import numpy as np
import tessreduce as tr

tpf, label = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'benchmark')

tess = tr.tessreduce(tpf=tpf, plot=False, verbose=1, timing=True, parallel=False, num_cores=1, phot_method='scene',
                     quality_bitmask='default', reduce=False,
                     vector_path='/Users/rridden/Documents/work/data/tess/TESSVectors')
# keep a contiguous block of frames so the orbit/background vectors still line up
sl = slice(0, n)
tess.flux = tess.flux[sl]
tess.flux_raw = tess.flux_raw[sl]
tess.mjd = tess.mjd[sl]
tess.quality = tess.quality[sl]
if getattr(tess, 'eflux', None) is not None and np.ndim(tess.eflux) == 3:
    tess.eflux = tess.eflux[sl]

prof = cProfile.Profile()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    prof.enable()
    tess.reduce()
    prof.disable()
print(buf.getvalue())
prof.dump_stats(os.path.join(out, f'profile_serial_{label}.prof'))
with open(os.path.join(out, f'profile_serial_{label}.txt'), 'w') as f:
    st = pstats.Stats(prof, stream=f)
    st.sort_stats('tottime').print_stats(50)
    st.sort_stats('cumulative').print_stats(80)
print('done', len(tess.flux), 'frames')
