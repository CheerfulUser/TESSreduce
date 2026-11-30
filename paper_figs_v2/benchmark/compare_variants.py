"""Side-by-side of two eval variants over the field set: 1-h and day-scale precision per magnitude bin (median ppm),
Q2 false flux, reduce time. usage: python3 compare_variants.py <variantA> <variantB> [labels...]"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fields import FIELDS
a, b = sys.argv[1:3]; labels = sys.argv[3:] or list(FIELDS)
root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'benchmark', 'eval')
for lab in labels:
    try:
        sa, sb = [json.load(open(f'{root}/{lab}/{v}/summary.json')) for v in (a, b)]
        da, db = [pd.read_csv(f'{root}/{lab}/{v}/stars.csv') for v in (a, b)]
    except FileNotFoundError as e:
        print(f'== {lab}: missing {e.filename}'); continue
    m = da.merge(db, on='name', suffixes=('_a', '_b'))
    cells = []
    for lo, hi in ((8, 11), (11, 12), (12, 13), (13, 15.5)):
        s = m[(m.mag_a >= lo) & (m.mag_a < hi)] if 'mag_a' in m else m[(m.mag >= lo) & (m.mag < hi)]
        if len(s) == 0: cells.append(f'T{lo}-{hi}: -'); continue
        cells.append(f'T{lo}-{hi} n={len(s)}: 1h {np.nanmedian(s.precision_ppm_a):.0f}->{np.nanmedian(s.precision_ppm_b):.0f} day {np.nanmedian(s.slow_ppm_a):.0f}->{np.nanmedian(s.slow_ppm_b):.0f} (better {np.mean(s.slow_ppm_b < s.slow_ppm_a) * 100:.0f}%)')
    print(f'== {lab}: reduce {sa["reduce_s"]:.0f}->{sb["reduce_s"]:.0f}s | Q2 fast {sa["q2"]["fast_counts"]:.2f}->{sb["q2"]["fast_counts"]:.2f} slow {sa["q2"]["slow_counts"]:.2f}->{sb["q2"]["slow_counts"]:.2f}')
    print('   ' + ' | '.join(cells))
