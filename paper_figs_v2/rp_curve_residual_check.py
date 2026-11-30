"""Residual structure of the TESS - G_RP colour curve near BP-RP = -0.5: which spectra lie there, by library."""
import json
import os
from glob import glob
import numpy as np

d = np.load('data/gaia_composite.npz')
t, bp, g, rp = d['mags'].T
src = d['src']
c = json.load(open('data/rp_colour_curve.json'))
x = bp - rp
res = (t - rp) * 1e3 - np.polyval(c['coeff'], x)
# spectrum names, in the order gaia_composite_test.library() read them (same filters)
CB = '/Users/rridden/Documents/work/code/calibrimbore/calibrimbore/data'
names = []
for folder in ('calspec', 'ckmodel'):
    for f in sorted(glob(f'{CB}/{folder}/*.dat')):
        w, fl = np.loadtxt(f, skiprows=1, usecols=(0, 1)).T
        ok = fl > 0
        if w[ok].min() > 3300 or w[ok].max() < 11270:
            continue
        names.append(os.path.basename(f)[:-4])
assert len(names) == len(x), (len(names), len(x))
o = np.argsort(x)
print(' BP-RP   resid  library  spectrum')
for i in o:
    if -0.9 <= x[i] <= 0.0:
        print('%6.2f %+7.1f  %-8s %s' % (x[i], res[i], 'model' if src[i] else 'calspec', names[i]))
for lab, m in (('calspec', src == 0), ('model', src == 1)):
    q = m & (x > -0.7) & (x < -0.3)
    print('%-8s -0.7 < BP-RP < -0.3: n=%d, mean residual %+.1f mmag' % (lab, q.sum(), res[q].mean() if q.any() else np.nan))
