"""Gaia XP check of the corrected Gaia TESS magnitude: per-star zp_XP - zp_T for Sector 34 TESSELLATE calibration
stars, where T = G_RP,AB + S((G_BP-G_RP)_AB) with the Riello et al. (2021) offsets (field_calibration.gaia_tess_mag),
compared with G_RP + 0.3561 alone; by colour bin and per cut."""
import numpy as np
import pandas as pd
from tessreduce.field_calibration import gaia_tess_mag, GAIA_RP_AB_OFFSET

s = pd.read_csv('data/xp_check/s34_xp_zeropoints.csv')
s['T'] = gaia_tess_mag(s.RPmag.values, s.BPmag.values)
s['d_corr'] = s.m_xp - s['T']
s['d_rp'] = s.m_xp - (s.RPmag + GAIA_RP_AB_OFFSET)
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
ok = np.isfinite(s.d_corr)
print('%d of %d stars inside the correction colour range' % (ok.sum(), len(s)))
for lab, col in (('G_RP + 0.3561 alone', 'd_rp'), ('G_RP + 0.3561 + S(BP-RP)', 'd_corr')):
    v = s.loc[ok, col]
    print('%-26s zp_XP - zp_T: median %+.4f, robust scatter %.4f per star' % (lab, np.median(v), mad(v)))
for lo, hi in ((0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.2)):
    q = ok & (s.bp_rp >= lo) & (s.bp_rp < hi)
    print('  Vega BP-RP %.1f-%.1f: n=%4d  RP alone %+.4f  corrected %+.4f' % (lo, hi, q.sum(), np.median(s.d_rp[q]), np.median(s.d_corr[q])))
pc = s[ok].groupby(['cam', 'ccd', 'cut']).d_corr.median()
print('per cut (corrected): median %+.4f, scatter %.4f, range %+.4f to %+.4f over %d cuts' % (pc.median(), mad(pc), pc.min(), pc.max(), len(pc)))
s.to_csv('data/xp_check/s34_xp_zeropoints_corrected.csv', index=False)
