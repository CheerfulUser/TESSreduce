"""TOI-519 sector 61: noise of SPOC and TESSreduce in low- and high-background frames separately.

Background state from SPOC SAP_BKG (interpolated onto TESSreduce times), split at its median. Fluxes on a common
total-star scale (SAP divided by FLFRCSAP). Out-of-transit only. Point-to-point scatter is scaled to a 200 s
cadence; 1-hour scatter from 1-hour bins."""
import json
import numpy as np
import lightkurve as lk
from exoplanet_toi519 import bin_to
from toi519_noise_test import oot_resid

d = json.load(open('data/toi519_s61_stats.json'))
P, t0, dur = d['period'], d['t0'], d['duration']
lc = lk.search_lightcurve('TIC 218795833', author='SPOC', sector=61, exptime=120)[0].download(quality_bitmask='default')
ff = lc.meta['FLFRCSAP']
ts = np.asarray(lc.time.value, float) + 56999.5
bk = np.asarray(lc.sap_bkg.value, float)
okb = np.isfinite(bk)
thr = np.nanmedian(bk[okb])
v = np.load('data/toi519_s61_variants.npz')
series = [('SPOC SAP (/FLFRCSAP)', ts, np.asarray(lc.sap_flux.value, float) / ff, 120.),
          ('SPOC PDCSAP', ts, np.asarray(lc.pdcsap_flux.value, float), 120.),
          ('TESSreduce poly 2', v['t'], v['poly2_nosf'], 200.),
          ('TESSreduce const + sky flat', v['t'], v['poly0_sf'], 200.)]
print('SAP_BKG median %.1f e/s splits low/high background' % thr)
print('%-30s %-5s %6s %10s %10s %8s' % ('', 'bkg', 'n', 'p2p(200s)', '1h', 'white1h'))
for lab, t, f, cad in series:
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    b = np.interp(t, ts[okb], bk[okb])
    q, rr = oot_resid(t, f, P, t0, dur)
    for side, m in (('low', b < thr), ('high', b >= thr)):
        s = q & m
        tt, r_ = t[s], rr[s]
        p2p = 1.4826 * np.median(np.abs(np.diff(r_))) / np.sqrt(2) * np.sqrt(cad / 200.)
        tb, rb = bin_to(tt, r_, 1 / 24)
        h1 = 1.4826 * np.nanmedian(np.abs(rb - np.nanmedian(rb)))
        white = p2p / np.sqrt(3600 / 200.)
        print('%-30s %-5s %6d %10.2f %10.2f %8.2f' % (lab, side, s.sum(), p2p, h1, white))
