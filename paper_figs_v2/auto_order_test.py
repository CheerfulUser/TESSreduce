"""Joint background-order + neighbour selection by control-position false flux (package default for difference
images), on the five supernovae, plus the same order choice applied to the TOI-519 catalogue-scene fit."""
import json
import numpy as np
from tessreduce import scene_photom as sp
from tessreduce.catalog_tools import external_load_cat
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from neighbour_rule_test import DEFECTS
from neighbour_regression import gaia_csv
from toi519_scene_test import render, VEC
from exoplanet_toi519 import stats
import tessreduce as tr

if __name__ == '__main__':
    for name in ['sn2020cdj', 'sn2020adw', 'sn2020yzo', 'sn2020fqv', 'sn2020ghq']:
        r = setup(name)
        t = r.mjd
        xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
        lo, hi = BASELINE[name]
        f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
        f = pre_zero(t, f, lo, hi)
        q = (t > lo) & (t < hi) & np.isfinite(f)
        p = np.polyfit(t[q], f[q], 1)
        extra = DEFECTS[name](t, f) if name in ('sn2020yzo', 'sn2020fqv') else {}
        print('%-10s chosen order %d, %d neighbours | pre rms %.2f slope %+.2f %s' % (
            name, r._scene_bkg_order, len(r._scene_neighbours), np.std(f[q] - np.polyval(p, t[q])), p[0],
            '  '.join('%s %+6.2f' % kv for kv in extra.items())), flush=True)
        np.savez('data/compare_v2/%s_auto.npz' % name, t=t, f=f, order=r._scene_bkg_order)

    d = json.load(open('data/toi519_s61_stats.json'))
    P, t0, dur, ra, dec = d['period'], d['t0'], d['duration'], d['ra'], d['dec']
    cat_path = gaia_csv('toi519', ra, dec)
    r = tr.tessreduce(ra=ra, dec=dec, sector=61, plot=False, verbose=0, calibrate=False,
                      catalogue_path=cat_path, vector_path=VEC, quality_bitmask='default')
    t = r.mjd
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(tx)), int(round(ty))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090)),
                        int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040)), r._prf_path)
    cat = external_load_cat(cat_path, 21)
    x, y = r.wcs.all_world2pix(cat.ra, cat.dec, 0)
    near = (np.abs(x - xi) <= 7) & (np.abs(y - yi) <= 7)
    x, y, mag = x[near], y[near], cat.mag.values[near]
    k = np.argmin(np.hypot(x - tx, y - ty))
    w = 10 ** (-0.4 * (mag - mag[k]))
    oth = np.arange(len(x)) != k
    S_all, S_nb = render(prf, x, y, w, xi, yi), render(prf, x[oth], y[oth], w[oth], xi, yi)
    cube = (r.flux + r.ref)[:, yi - 4:yi + 5, xi - 4:xi + 5]
    refc = r.ref[yi - 4:yi + 5, xi - 4:xi + 5].ravel()
    for order in (0, 1, 2):
        A, _ = sp.build_design_matrix(prf, 4.0, (x[k] - xi, y[k] - yi), [], 9, poly_order=order)
        s = np.linalg.lstsq(np.column_stack([S_all, A[:, 3:]]), refc, rcond=None)[0][0]
        sub = cube - (s * S_nb).reshape(9, 9)[None]
        _, sc = sp.select_neighbours_by_controls(prf, 4.0, (x[k] - xi, y[k] - yi), [], 9, sub, poly_order=order, return_score=True,
                                                 smooth=max(int(round(0.25 / np.nanmedian(np.diff(t)))) | 1, 3))
        D = sub.reshape(len(t), -1)
        live = np.isfinite(D).all(1)
        f = np.full(len(t), np.nan)
        f[live] = np.linalg.lstsq(A, D[live].T, rcond=None)[0][0]
        ok = np.isfinite(f)
        st = stats(t[ok], f[ok] / np.nanmedian(f[ok]), P, t0, dur)
        print('TOI-519 scene, order %d: control false-flux score %.4g | depth %.4f rms_1h %.4f' % (order, sc, st['depth'], st['rms_1h']), flush=True)
