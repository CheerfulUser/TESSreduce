"""Plot TOI-519 sector 61: SPOC SAP and PDCSAP against the TESSreduce catalogue-scene variants, as time series and
phase-folded, each normalised to its own median."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import lightkurve as lk
from exoplanet_toi519 import bin_to

d = json.load(open('data/toi519_s61_stats.json'))
P, t0 = d['period'], d['t0']
lc = lk.search_lightcurve('TIC 218795833', author='SPOC', sector=61, exptime=120)[0].download(quality_bitmask='default')
ts = np.asarray(lc.time.value, float) + 56999.5
v = np.load('data/toi519_s61_variants.npz')
series = [('SPOC SAP', ts, np.asarray(lc.sap_flux.value, float), 'royalblue'),
          ('SPOC PDCSAP', ts, np.asarray(lc.pdcsap_flux.value, float), 'red'),
          ('TESSreduce scene, poly 2', v['t'], v['poly2_nosf'], 'grey'),
          ('TESSreduce scene, constant bkg + sky flat', v['t'], v['poly0_sf'], 'k')]
fig, axs = plt.subplots(len(series), 2, figsize=(12, 2.4 * len(series)), gridspec_kw=dict(width_ratios=[3, 1]))
for (lab, t, f, c), (a1, a2) in zip(series, axs):
    ok = np.isfinite(f)
    t, f = t[ok], f[ok] / np.nanmedian(f[ok])
    tb, fb = bin_to(t, f, 1 / 24)
    a1.plot(t, f, '.', ms=1, c=c, alpha=0.3, rasterized=True)
    a1.plot(tb, fb, '-', lw=1, c=c)
    a1.set_ylim(0.85, 1.05)
    a1.set_ylabel('Normalised flux')
    a1.set_title(lab, fontsize=10, loc='left')
    ph = ((t - t0 + 0.5 * P) % P) / P - 0.5
    o = np.argsort(ph)
    pb, fpb = bin_to(ph[o] * P * 24, f[o], 0.25)
    a2.plot(ph * P * 24, f, '.', ms=1, c=c, alpha=0.3, rasterized=True)
    a2.plot(pb, fpb, 'o-', ms=3, lw=1, c=c)
    a2.set_xlim(-3, 3)
    a2.set_ylim(0.85, 1.05)
    a2.set_ylabel('Normalised flux')
axs[-1, 0].set_xlabel('Time (MJD)')
axs[-1, 1].set_xlabel('Hours from mid-transit')
fig.tight_layout()
fig.savefig('diagnostics/toi519_s61_lcs.png', dpi=130, bbox_inches='tight')
