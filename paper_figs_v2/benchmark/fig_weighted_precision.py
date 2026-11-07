"""Figure: 1-h precision against magnitude for the yzo test stars, fixed-PRF scene fit unweighted and weighted,
per-frame ePSF (weighted), 3x3 aperture, and the TESS-SPOC SAP / QLP SAP values of the same stars (E12).
usage: python3 fig_weighted_precision.py
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.path.dirname(HERE), 'data', 'benchmark', 'eval', 'yzo', 'speed1')
OUT = os.path.join(os.path.dirname(HERE), 'data', 'benchmark', 'eval', 'yzo', 'figs')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 10})

u = pd.read_csv(os.path.join(D, 'e13_stars_ridge1.csv'))        # unweighted fits
w = pd.read_csv(os.path.join(D, 'e13_stars_ridge1_w.csv'))      # weighted fits
pub = pd.read_csv(os.path.join(D, 'e12_stars.csv'))              # SPOC / QLP SAP of the bright TIC stars

fig, ax = plt.subplots(figsize=(7, 4.6))
ax.plot(u.mag, u.fixed, 'o', ms=5, mfc='none', color='grey', label='Scene fit, fixed PRF, unweighted (previous)')
ax.plot(w.mag, w.fixed, 'o', ms=5, color='k', label='Scene fit, fixed PRF, weighted (new)')
ax.plot(w.mag, w.epsf, 's', ms=4, color='tab:blue', mfc='none', label='Scene fit, per-frame ePSF, weighted')
ax.plot(w.mag, w.ap3, '^', ms=5, color='tab:orange', mfc='none', label=r'3$\times$3 aperture')
ax.plot(pub.tmag, pub['TESS-SPOC_sap_flux'], 'D', ms=5, color='tab:red', label='TESS-SPOC SAP (same stars)')
ax.plot(pub.tmag, pub['QLP_sap_flux'], 'v', ms=5, color='tab:cyan', label='QLP SAP (same stars)')
ax.set_yscale('log')
ax.set_xlabel(r'Gaia $G_{RP}$ (AB) / TESS magnitude')
ax.set_ylabel('1 hr precision (ppm)')
ax.set_title('SN 2020yzo field, Sector 31: isolated stars')
ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=8, loc='upper left')
fig.tight_layout()
path = os.path.join(OUT, 'weighted_precision_vs_mag.png')
fig.savefig(path, dpi=150)
print('saved', path)
os.system(f'open {path}')

# binned summary
print('median 1-h precision (ppm) per magnitude bin:')
for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 14)):
    su, sw = u[(u.mag >= lo) & (u.mag < hi)], w[(w.mag >= lo) & (w.mag < hi)]
    print(f'  T {lo}-{hi}: unweighted {np.nanmedian(su.fixed):.0f}  weighted {np.nanmedian(sw.fixed):.0f}  ePSF-w {np.nanmedian(sw.epsf):.0f}  3x3 {np.nanmedian(sw.ap3):.0f}')
