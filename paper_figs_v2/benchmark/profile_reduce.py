"""Profile a full TESSreduce reduction of a cached cutout with cProfile and record the peak memory.

usage: python3 -u profile_reduce.py <tpf.fits> <label>
writes data/benchmark/profile_<label>.prof, profile_<label>.txt (top cumulative + tottime) and
profile_<label>.json (stage times, peak RSS, frames, size).
"""
import cProfile
import json
import os
import pstats
import re
import resource
import sys
import time
import io
import contextlib

import numpy as np
import tessreduce as tr

tpf, label = sys.argv[1], sys.argv[2]
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'benchmark')
os.makedirs(out, exist_ok=True)

t0 = time.perf_counter()
tess = tr.tessreduce(tpf=tpf, plot=False, verbose=1, timing=True, backend='loky', phot_method='scene',
                     quality_bitmask='default', reduce=False,
                     vector_path='/Users/rridden/Documents/work/data/tess/TESSVectors')
t_load = time.perf_counter() - t0

buf = io.StringIO()
prof = cProfile.Profile()
t0 = time.perf_counter()
with contextlib.redirect_stdout(buf):
    prof.enable()
    tess.reduce()
    prof.disable()
t_reduce = time.perf_counter() - t0
log = buf.getvalue()
print(log)

prof.dump_stats(os.path.join(out, f'profile_{label}.prof'))
with open(os.path.join(out, f'profile_{label}.txt'), 'w') as f:
    st = pstats.Stats(prof, stream=f)
    st.sort_stats('cumulative').print_stats(60)
    st.sort_stats('tottime').print_stats(40)

peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
stages = {}
for line in log.splitlines():
    m = re.match(r'\s*(.+?)\s+([\d.]+)s\s+\(\s*[\d.]+%\)', line)
    if m:
        stages.setdefault(m.group(1), []).append(float(m.group(2)))
rec = dict(tpf=tpf, label=label, n_frames=int(len(tess.flux)), shape=list(tess.flux.shape[1:]),
           load_s=t_load, reduce_s=t_reduce, peak_rss_gb=peak_gb, stages=stages,
           lc_std=float(np.nanstd(tess.lc[1])))
with open(os.path.join(out, f'profile_{label}.json'), 'w') as f:
    json.dump(rec, f, indent=1)
print(f'\n{label}: load {t_load:.1f}s, reduce {t_reduce:.1f}s, peak RSS {peak_gb:.1f} GB, {len(tess.flux)} frames')
