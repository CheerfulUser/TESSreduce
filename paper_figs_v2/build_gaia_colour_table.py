"""Tabulate the packaged G_RP -> TESS colour correction, TESS_AB - G_RP,AB = S(BP - RP)_AB, where S is the
least-squares cubic spline fitted to synthetic photometry of the 49 Castelli-Kurucz models (data/gaia_composite.npz,
gaia_composite_test.py), with interior knots at quantiles of the model colours, their number chosen by the
one-standard-error leave-one-out rule (data/rp_colour_ck.json,
rp_colour_ck.py). The Calspec spectra are kept out of the fit as an independent test.

Output: tessreduce/gaia_rp_tess_colour.csv, the spline sampled every 0.002 mag in (BP-RP)_AB over the fitted range;
linear interpolation of this table reproduces the spline to < 0.01 mmag."""
import os
import json
import numpy as np
from scipy.interpolate import LSQUnivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'tessreduce', 'gaia_rp_tess_colour.csv')

d = np.load(os.path.join(HERE, 'data', 'gaia_composite.npz'))
t, bp, g, rp = d['mags'].T
x = bp - rp
y = (t - rp) * 1e3
use = d['src'] == 1  # Castelli-Kurucz models only
o = np.argsort(x[use])
xs, ys = x[use][o], y[use][o]
kn = json.load(open(os.path.join(HERE, 'data', 'rp_colour_ck.json')))['spline_knots']
spl = LSQUnivariateSpline(xs + np.arange(len(xs)) * 1e-9, ys, kn, k=3)

grid = np.round(np.arange(np.ceil(xs.min() * 500) / 500, xs.max(), 0.002), 3)
fine = np.linspace(grid[0], grid[-1], 20001)
err = np.abs(np.interp(fine, grid, spl(grid)) - spl(fine)).max()
with open(OUT, 'w') as fh:
    fh.write('# TESSreduce Gaia G_RP -> TESS colour correction: TESS_AB - G_RP,AB (mmag) against (G_BP - G_RP)_AB.\n'
             f'# Least-squares cubic spline ({len(kn)} interior knots) through synthetic photometry of {use.sum()} Castelli-Kurucz models\n'
             '# (calibrimbore TESS response and Gaia DR3 passbands); valid only inside this range.\n'
             'bp_rp_ab,tess_minus_rp_mmag\n')
    for a, b in zip(grid, spl(grid)):
        fh.write(f'{a:.3f},{b:.3f}\n')
print('knots', np.round(spl.get_knots(), 4).tolist()); print('B-spline coefficients', np.round(spl.get_coeffs(), 4).tolist())
print(f'{len(grid)} rows, BP-RP {grid[0]:.3f} to {grid[-1]:.3f} -> {OUT}; max interpolation error {err * 1e3:.4f} micro-mag')
for c in (0.5, 1.0, 1.2, 1.5, 1.8):
    print('  correction at BP-RP = %.1f: %+.2f mmag' % (c, float(spl(c))))
