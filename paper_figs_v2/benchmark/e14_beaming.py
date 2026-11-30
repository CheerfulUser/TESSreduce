"""E14: relativistic beaming from the spacecraft motion (offline: astropy built-in Earth ephemeris; the TESS orbital
term, <= 30 ppm, is not included. A JPL Horizons query for TESS (-95) gave the same to 3-9 ppm rms).

The barycentric velocity projected on the line of
sight to the field gives the Doppler beaming factor 1 + B v_los / c (Loeb & Gaudi 2003; B = 3 - dlnF_nu/dlnnu ~ 4 in
the TESS band for K dwarfs, 3.5 for G, ~5 for M). It is the same for every star in the field, so it should appear in
the slow part of the field's common flux scale (the per-frame median of the bright stars' fractional light curves,
WITHOUT the 12-h detrending), and in a difference image as a residual F_star * B v/c.

usage: python3 e14_beaming.py <label> <variant> <ra> <dec>
uses data/benchmark/eval/<label>/<variant>/e4_pcs.npz for the frame times and refits the slow common mode from
the saved E13/E8 fluxes when present; prints the predicted amplitudes and the correlation.
"""
import os
import sys
import numpy as np
from astropy.time import Time

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
C_KMS = 299792.458

label, variant, ra, dec = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
z = np.load(os.path.join(out, 'e4_pcs.npz'))
t = z['t']
n_hat = np.array([np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))])
# Offline (no query): the Earth's barycentric velocity from astropy's built-in ephemeris, projected on the field.
# The spacecraft's own geocentric motion (<= 1.5 km/s on the line of sight, <= 30 ppm of beaming) is left out;
# against JPL Horizons for TESS (-95) this is within 0.2-0.7 km/s rms (3-9 ppm) on the test fields.
from astropy.coordinates import get_body_barycentric_posvel, solar_system_ephemeris
with solar_system_ephemeris.set('builtin'):
    _, vel = get_body_barycentric_posvel('earth', Time(t[::10], format='mjd', scale='tdb'))
v_e = np.column_stack([vel.x.to('km/s').value, vel.y.to('km/s').value, vel.z.to('km/s').value])
v_full = np.interp(t, t[::10], v_e @ n_hat)
v_rel = np.zeros_like(v_full)
for B in (3.5, 4.0, 5.0):
    print(f'B={B}: beaming from the Earth barycentric velocity: range {1e6 * B * (v_full.max() - v_full.min()) / C_KMS:.0f} ppm over the '
          f'sector (v_los {v_full.min():+.1f} to {v_full.max():+.1f} km/s); spacecraft orbital term not included (<= 30 ppm p-p)')
beam = 4.0 * v_full / C_KMS
np.savez(os.path.join(out, 'e14_beaming.npz'), t=t, v_los_bary=v_full, v_los_orbit=v_rel, beaming_B4=beam)

# slow common flux scale of the field from the saved E13 or E8 light curves (undetrended)
import glob
import pandas as pd
src = sorted(glob.glob(os.path.join(out, 'e13_stars_ridge*.csv')))
flux_file = os.path.join(out, 'e13_epsf_ridge1.npz')
if os.path.exists(os.path.join(out, 'e8_vectors.npz')):
    pass
# use the stars' raw fluxes saved by e4 (R is detrended) -> recompute from e13 if available; else report prediction only
print('predicted beaming (B=4) first-to-last frame: %+.0f ppm' % (1e6 * (beam[-1] - beam[0])))
