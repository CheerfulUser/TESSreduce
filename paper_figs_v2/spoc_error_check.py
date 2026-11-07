"""TOI-519 sector 61 SPOC 2-min: are the quoted errors consistent with the scatter, and how is PDCSAP related to
SAP (additive crowding subtraction then flux-fraction division, or something else)?"""
import json
import numpy as np
import lightkurve as lk
from toi519_noise_test import oot_resid

if __name__ == '__main__':
    d = json.load(open('data/toi519_s61_stats.json'))
    P, t0, dur = d['period'], d['t0'], d['duration']
    lc = lk.search_lightcurve('TIC 218795833', author='SPOC', sector=61, exptime=120)[0].download(quality_bitmask='default')
    h = lc.meta
    c, ff = h['CROWDSAP'], h['FLFRCSAP']
    t = np.asarray(lc.time.value, float) + 56999.5
    sap, esap = np.asarray(lc.sap_flux.value, float), np.asarray(lc.sap_flux_err.value, float)
    pdc, epdc = np.asarray(lc.pdcsap_flux.value, float), np.asarray(lc.pdcsap_flux_err.value, float)
    bkg = np.asarray(lc.sap_bkg.value, float)
    ok = np.isfinite(sap) & np.isfinite(pdc)
    t, sap, esap, pdc, epdc, bkg = t[ok], sap[ok], esap[ok], pdc[ok], epdc[ok], bkg[ok]
    q, _ = oot_resid(t, sap, P, t0, dur)

    for lab, f, e in (('SAP', sap, esap), ('PDCSAP', pdc, epdc)):
        rr = f[q] - np.nanmedian(f[q])
        p2p = 1.4826 * np.median(np.abs(np.diff(rr))) / np.sqrt(2)
        print('%-7s median %.1f e/s; median quoted error %.2f e/s; point-to-point scatter %.2f e/s; ratio scatter/error %.2f' % (
            lab, np.median(f), np.median(e), p2p, p2p / np.median(e)))
    print('\nerror ratio PDCSAP/SAP: median %.3f ; 1/FLFRCSAP = %.3f' % (np.median(epdc / esap), 1 / ff))
    pred = (sap - (1 - c) * np.median(sap)) / ff
    print('PDCSAP vs (SAP - (1-CROWDSAP)*median SAP)/FLFRCSAP: median ratio %.4f, scatter of ratio %.4f' % (np.median(pdc / pred), np.std(pdc / pred)))
    print('PDCSAP vs SAP/(CROWDSAP*FLFRCSAP) (pure scaling): median ratio %.4f' % np.median(pdc / (sap / (c * ff))))
    print('CROWDSAP %.4f  FLFRCSAP %.4f' % (c, ff))
    # photon-noise expectation for the SAP aperture: 2-min cadence, 0.8 * 0.99 effective exposure
    texp = 120 * 0.8 * 0.99
    npix = np.sum(np.asarray(lc.meta.get('APERTURE_MASK', np.zeros(1))) > 0) if 'APERTURE_MASK' in lc.meta else np.nan
    print('SAP background (sum over aperture) median %.1f e/s' % np.median(bkg))
    shot = np.sqrt((np.median(sap) + np.median(bkg)) * texp) / texp
    print('photon noise from source + background in aperture (no read noise): %.2f e/s per 2-min point' % shot)
