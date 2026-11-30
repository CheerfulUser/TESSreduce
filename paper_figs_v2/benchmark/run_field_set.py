"""Run the standard evaluation (eval_reduction: Q1 1-h and day-scale precision, Q2 false flux, hashes, timing) on the
field set for one variant, sequentially, and print a table. usage: python3 -u run_field_set.py <variant> [phot_method] [labels...]"""
import os, sys, subprocess, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fields import FIELDS, EXTRA
variant = sys.argv[1]
phot = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None
labels = sys.argv[3:] or EXTRA
env = dict(os.environ)
if phot:
    env['TR_EVAL_PHOT'] = phot
for lab in labels:
    f = FIELDS[lab]
    log = f'eval_{lab}_{variant}.log'
    print(f'== {lab}: {f["note"]}', flush=True)
    with open(log, 'w') as fh:
        subprocess.run(['python3', '-u', 'eval_reduction.py', f['tpf'], lab, variant] + os.environ.get('TR_EVAL_KW', '').split(), stdout=fh, stderr=subprocess.STDOUT, env=env)
    p = f'../data/benchmark/eval/{lab}/{variant}/summary.json'
    if not os.path.exists(p):
        print('   FAILED (see', log, ')', flush=True)
        continue
    s = json.load(open(p))
    d = pd.read_csv(f'../data/benchmark/eval/{lab}/{variant}/stars.csv')
    cells = []
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 15.5)):
        b = d[(d.mag >= lo) & (d.mag < hi)]
        cells.append(f'T{lo}-{hi}: n={len(b)} {np.nanmedian(b.precision_ppm):.0f}/{np.nanmedian(b.slow_ppm):.0f}' if len(b) else f'T{lo}-{hi}: -')
    print(f'   reduce {s["reduce_s"]:.0f}s, Q1 {s["q1"]["time_s"]:.0f}s, frames {s["n_frames"]}; 1-h/day-scale ppm: ' + ' | '.join(cells), flush=True)
    print(f'   Q2 empty positions n={s["q2"]["n"]}: fast {s["q2"]["fast_counts"]:.2f} slow {s["q2"]["slow_counts"]:.2f} counts; formal/measured {s["q1"]["formal_over_measured"]:.2f}', flush=True)
