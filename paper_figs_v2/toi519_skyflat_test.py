"""TOI-519 sector 61: does a per-pixel 'sky flat' remove the scattered-light-correlated noise?

A pixel whose response differs from the flat field by delta leaves delta * (B(t) - B_ref) in the difference image.
delta is measured per pixel by regressing the difference flux on the local sky level B(t) over the whole sector;
the correction diff -> diff - delta * (B - B_ref) is then applied before the catalogue scene fit."""
import json
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from tessreduce.catalog_tools import external_load_cat
from tessreduce.adaptive_background import get_tessvectors
from exoplanet_toi519 import stats, bin_to
from neighbour_regression import gaia_csv
from toi519_scene_test import render, VEC
from toi519_noise_test import oot_resid, hour_rms

if __name__ == '__main__':
    d = json.load(open('data/toi519_s61_stats.json'))
    P, t0, dur, ra, dec = d['period'], d['t0'], d['duration'], d['ra'], d['dec']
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
    S_all = render(prf, x, y, w, xi, yi)
    S_nb = render(prf, x[oth], y[oth], w[oth], xi, yi)
    vec = get_tessvectors(r.sector, r.camera, VEC)
    earth = np.interp(t, vec['MidTime'].values + 57000, vec['Earth_Camera_Angle'].values)

    def scene_lc(diffcube, poly_order):
        h = 4
        A9, _ = sp.build_design_matrix(prf, 4.0, (x[k] - xi, y[k] - yi), [], 9, poly_order=poly_order)
        Atar, Apoly = A9[:, :3], A9[:, 3:]
        cube = (diffcube + r.ref)[:, yi - h:yi + h + 1, xi - h:xi + h + 1].reshape(len(t), -1)
        refc = r.ref[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()
        s = np.linalg.lstsq(np.column_stack([S_all, Apoly]), refc, rcond=None)[0][0]
        sub = cube - (s * S_nb)[None]
        live = np.isfinite(sub).all(1)
        f = np.full(len(t), np.nan)
        f[live] = np.linalg.lstsq(np.column_stack([Atar, Apoly]), sub[live].T, rcond=None)[0][0]
        return f

    def report(lab, f):
        ok = np.isfinite(f)
        st = stats(t[ok], f[ok] / np.nanmedian(f[ok]), P, t0, dur)
        q, rr = oot_resid(t[ok], f[ok], P, t0, dur)
        tb, rb = bin_to(t[ok][q], rr[q], 1 / 24)
        _, eb = bin_to(t[ok][q], earth[ok][q], 1 / 24)
        print('%-40s depth %.4f  1-h scatter %.2f e/s (%.4f)  corr with Earth angle %+.2f' % (
            lab, st['depth'], hour_rms(t[ok][q], rr[q]), st['rms_1h'], np.corrcoef(rb, eb)[0, 1]), flush=True)

    # local sky level per frame (background model median in a 15x15 box around the target)
    B = np.nanmedian(r.bkg[:, yi - 7:yi + 8, xi - 7:xi + 8], (1, 2))
    Bref = np.nanmedian(B[np.abs(t - t[r.ref_ind]) < r._ref_time_window])
    dB = B - Bref
    live = np.isfinite(dB) & np.isfinite(r.flux).all((1, 2))
    Dl = r.flux[live]
    delta = np.einsum('t,tij->ij', dB[live], Dl) / np.sum(dB[live] ** 2)    # per-pixel response error
    corr = r.flux - dB[:, None, None] * delta[None]
    np.set_printoptions(linewidth=200, precision=4, suppress=True)
    print('sky-flat delta around the target (fraction of sky change):\n', delta[yi - 4:yi + 5, xi - 4:xi + 5])
    print('median |delta| over the cutout %.4f' % np.nanmedian(np.abs(delta)))
    saved = {'t': t}
    for po in (2, 0):
        for lab, cube in (('nosf', r.flux), ('sf', corr)):
            f = scene_lc(cube, po)
            report('poly %d, %s' % (po, 'sky flat' if lab == 'sf' else 'no sky flat'), f)
            saved['poly%d_%s' % (po, lab)] = f
    np.savez('data/toi519_s61_variants.npz', **saved)
