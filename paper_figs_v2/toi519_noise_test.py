"""TOI-519 sector 61: where does TESSreduce's correlated noise come from, compared with SPOC in e/s?

Uses the catalogue scene model of toi519_scene_test.py (static Gaia scene subtracted, target amplitude free).
1. SPOC SAP / PDCSAP scatter converted to e/s.
2. TESSreduce out-of-transit residuals: autocorrelation and correlation with per-frame diagnostics.
3. Candidate fixes scored on 1-hour scatter (fraction and e/s) and depth."""
import json
import numpy as np
import lightkurve as lk
import tessreduce as tr
from tessreduce import scene_photom as sp
from tessreduce.catalog_tools import external_load_cat
from tessreduce.adaptive_background import get_tessvectors
from exoplanet_toi519 import stats, bin_to
from neighbour_regression import gaia_csv
from toi519_scene_test import render, VEC, BIG, FIT


def oot_resid(t, f, P, t0, dur):
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    q = (np.abs(ph) > 1.5 * dur) & np.isfinite(f)
    return q, f - np.nanmedian(f[q])


def hour_rms(t, f):
    tb, fb = bin_to(t, f, 1 / 24)
    return 1.4826 * np.nanmedian(np.abs(fb - np.nanmedian(fb)))


if __name__ == '__main__':
    d = json.load(open('data/toi519_s61_stats.json'))
    P, t0, dur, ra, dec = d['period'], d['t0'], d['duration'], d['ra'], d['dec']

    lc = lk.search_lightcurve('TIC 218795833', author='SPOC', sector=61, exptime=120)[0].download(quality_bitmask='default')
    for col in ('sap_flux', 'pdcsap_flux'):
        f = np.asarray(lc[col].value, float)
        ts = np.asarray(lc.time.value, float) + 56999.5
        ok = np.isfinite(f)
        q, rr = oot_resid(ts[ok], f[ok], P, t0, dur)
        print('SPOC %-12s median %.1f e/s, 1-h scatter %.2f e/s (%.4f fractional)' % (col, np.nanmedian(f[ok]), hour_rms(ts[ok][q], rr[q]),
              hour_rms(ts[ok][q], rr[q]) / np.nanmedian(f[ok])))

    cat_path = gaia_csv('toi519', ra, dec)
    r = tr.tessreduce(ra=ra, dec=dec, sector=61, plot=False, verbose=0, calibrate=False,
                      catalogue_path=cat_path, vector_path=VEC, quality_bitmask='default')
    t = r.mjd
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(tx)), int(round(ty))
    col_ = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row_ = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col_, row_, r._prf_path)
    cat = external_load_cat(cat_path, 21)
    x, y = r.wcs.all_world2pix(cat.ra, cat.dec, 0)
    near = (np.abs(x - xi) <= 7) & (np.abs(y - yi) <= 7)
    x, y, mag = x[near], y[near], cat.mag.values[near]
    k = np.argmin(np.hypot(x - tx, y - ty))
    w = 10 ** (-0.4 * (mag - mag[k]))
    oth = np.arange(len(x)) != k

    def fit_lc(size, poly_order, drop=None):
        global BIG
        h = size // 2
        S_all = render(prf, x, y, w, xi, yi)
        S_nb = render(prf, x[oth], y[oth], w[oth], xi, yi)
        cut = (FIT - size) // 2
        m9 = np.zeros((FIT, FIT), bool)
        m9[cut:cut + size, cut:cut + size] = True
        m9 = m9.ravel()
        A9, _ = sp.build_design_matrix(prf, (size - 1) / 2, (x[k] - xi, y[k] - yi), [], size, poly_order=poly_order)
        Atar, Apoly = A9[:, :3], A9[:, 3:]
        cube = (r.flux + r.ref)[:, yi - h:yi + h + 1, xi - h:xi + h + 1].reshape(len(t), -1)
        refc = r.ref[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()
        s = np.linalg.lstsq(np.column_stack([S_all[m9], Apoly]), refc, rcond=None)[0][0]
        sub = cube - (s * S_nb[m9])[None]
        live = np.isfinite(sub).all(1)
        if drop is not None:
            live &= ~drop
        f = np.full(len(t), np.nan)
        f[live] = np.linalg.lstsq(np.column_stack([Atar, Apoly]), sub[live].T, rcond=None)[0][0]
        return f

    f = fit_lc(9, 2)
    ok = np.isfinite(f)
    q, rr = oot_resid(t[ok], f[ok], P, t0, dur)
    tt, res = t[ok][q], rr[q]
    print('\nTESSreduce scene: median %.1f e/s, 1-h scatter %.2f e/s (%.4f fractional), per-point %.2f e/s' % (
        np.nanmedian(f), hour_rms(tt, res), hour_rms(tt, res) / np.nanmedian(f), 1.4826 * np.median(np.abs(res))))
    print('autocorrelation at lag 1, 3, 9, 18, 54 frames (200 s): %s' % np.round([np.corrcoef(res[:-L], res[L:])[0, 1] for L in (1, 3, 9, 18, 54)], 2))

    idx = np.where(ok)[0][q]
    e = r.residual_shifts()
    B = np.nanmedian(r.bkg[:, yi - 4:yi + 5, xi - 4:xi + 5], (1, 2))
    gy_, gx_ = [np.nanmean(np.gradient(r.bkg[:, yi - 6:yi + 7, xi - 6:xi + 7], axis=a), (1, 2)) for a in (1, 2)]
    vec = get_tessvectors(r.sector, r.camera, VEC)
    vt = vec['MidTime'].values + 57000
    tp = lk.read(r.tpf) if isinstance(getattr(r, 'tpf', None), str) else None
    feats = {'shift residual ex': e[:, 0], 'shift residual ey': e[:, 1], 'background level': B, 'background grad x': gx_,
             'background grad y': gy_, 'earth angle': np.interp(t, vt, vec['Earth_Camera_Angle'].values),
             'moon angle': np.interp(t, vt, vec['Moon_Camera_Angle'].values), 'applied shift row': r.shift[:, 0], 'applied shift col': r.shift[:, 1]}
    print('\ncorrelation of out-of-transit residuals with per-frame diagnostics (both 1-h binned):')
    _, rb = bin_to(tt, res, 1 / 24)
    out = []
    for name, v in feats.items():
        _, vb = bin_to(tt, v[idx], 1 / 24)
        okb = np.isfinite(vb) & np.isfinite(rb)
        if okb.sum() > 10 and np.std(vb[okb]) > 0:
            out.append((abs(np.corrcoef(vb[okb], rb[okb])[0, 1]), name, np.corrcoef(vb[okb], rb[okb])[0, 1]))
    for _, name, c in sorted(out, reverse=True):
        print('   %-22s r = %+.2f' % (name, c))

    print('\ncandidate fixes:')
    hi_bkg = B > np.nanpercentile(B, 75)
    for lab, kw in [('9x9, poly 2 (baseline)', dict(size=9, poly_order=2)), ('9x9, constant background', dict(size=9, poly_order=0)),
                    ('7x7, poly 2', dict(size=7, poly_order=2)), ('9x9, poly 2, drop top-25% background frames', dict(size=9, poly_order=2, drop=hi_bkg))]:
        f = fit_lc(**kw)
        ok = np.isfinite(f)
        st = stats(t[ok], f[ok] / np.nanmedian(f[ok]), P, t0, dur)
        q, rr = oot_resid(t[ok], f[ok], P, t0, dur)
        print('   %-44s depth %.4f  1-h scatter %.2f e/s (%.4f)  n %d' % (lab, st['depth'], hour_rms(t[ok][q], rr[q]), st['rms_1h'], ok.sum()), flush=True)
