"""TOI-519 sector 61: lightweight catalogue scene model (the SynDiff idea without an image template).

Every Gaia source within 7 px is placed at its exact sub-pixel position with its catalogue flux and rendered
through the local pixel-integrated TESS PRF (equivalent to a 4x oversampled scene convolved and binned).
1. The reference image is fitted as s * (whole catalogue scene) + polynomial: one scale fixes every source's
   flux from the Gaia flux ratios, so neighbour light is modelled and subtracted, never divided out.
2. Each frame (reference added back) is fitted as a_t * target PRF + target PRF derivatives + the static
   neighbour scene + its x/y derivatives (pointing jitter moves blended light) + polynomial.
Depth and scatter use the statistics of exoplanet_toi519.py."""
import json
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from tessreduce.catalog_tools import external_load_cat
from exoplanet_toi519 import stats
from neighbour_regression import gaia_csv

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
BIG, FIT = 15, 9


def render(prf, xs, ys, ws, xi, yi, dx=0.0, dy=0.0):
    """Sum of pixel-integrated PRFs on a BIG x BIG grid centred on pixel (xi, yi), cut to the FIT x FIT stamp."""
    img = np.zeros(BIG * BIG)
    for x, y, w in zip(xs, ys, ws):
        img += w * sp.prf_column(prf, (BIG - 1) / 2, x - xi + dx, y - yi + dy, BIG)
    h = (BIG - FIT) // 2
    return img.reshape(BIG, BIG)[h:h + FIT, h:h + FIT].ravel()


if __name__ == '__main__':
    d = json.load(open('data/toi519_s61_stats.json'))
    P, t0, dur = d['period'], d['t0'], d['duration']
    ra, dec = d['ra'], d['dec']
    cat_path = gaia_csv('toi519', ra, dec)
    r = tr.tessreduce(ra=ra, dec=dec, sector=61, plot=False, verbose=0, calibrate=False,
                      catalogue_path=cat_path, vector_path=VEC, quality_bitmask='default')
    t = r.mjd
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(tx)), int(round(ty))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)

    cat = external_load_cat(cat_path, 21)
    x, y = r.wcs.all_world2pix(cat.ra, cat.dec, 0)
    near = (np.abs(x - xi) <= 7) & (np.abs(y - yi) <= 7)
    x, y, mag = x[near], y[near], cat.mag.values[near]
    k = np.argmin(np.hypot(x - tx, y - ty))
    w = 10 ** (-0.4 * (mag - mag[k]))           # fluxes relative to the target's catalogue flux
    others = np.arange(len(x)) != k
    print('target catalogue mag %.2f; %d other sources within 7 px' % (mag[k], others.sum()))

    S_all = render(prf, x, y, w, xi, yi)
    S_nb = render(prf, x[others], y[others], w[others], xi, yi)
    P_t = render(prf, [x[k]], [y[k]], [1.0], xi, yi)
    print('Gaia share of stamp model flux belonging to the target: %.3f' % (P_t.sum() / S_all.sum()))
    e = 0.05
    dSx = (render(prf, x[others], y[others], w[others], xi, yi, dx=e) - render(prf, x[others], y[others], w[others], xi, yi, dx=-e)) / (2 * e)
    dSy = (render(prf, x[others], y[others], w[others], xi, yi, dy=e) - render(prf, x[others], y[others], w[others], xi, yi, dy=-e)) / (2 * e)

    poly, _ = sp.build_design_matrix(prf, 4.0, (x[k] - xi, y[k] - yi), [], FIT, poly_order=2)
    # poly columns are the trailing ones; target PRF + its derivatives are the first three
    Atar, Apoly = poly[:, :3], poly[:, 3:]

    h = FIT // 2
    cube = (r.flux + r.ref)[:, yi - h:yi + h + 1, xi - h:xi + h + 1].reshape(len(t), -1)
    refc = r.ref[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()
    # 1. static scene from the reference: one scale for the whole catalogue scene
    A0 = np.column_stack([S_all, Apoly])
    s = np.linalg.lstsq(A0, refc, rcond=None)[0][0]
    print('reference scale %.1f e/s per unit target catalogue flux; scene explains %.1f%% of reference variance' % (
        s, 100 * (1 - np.var(refc - A0 @ np.linalg.lstsq(A0, refc, rcond=None)[0]) / np.var(refc))))
    static_nb = s * S_nb

    def lightcurve(A, data):
        live = np.isfinite(data).all(1)
        f = np.full(len(t), np.nan)
        f[live] = np.linalg.lstsq(A, data[live].T, rcond=None)[0][0]
        return f

    out = {}

    def report(lab, f):
        ok = np.isfinite(f)
        st = stats(t[ok], f[ok] / np.nanmedian(f[ok]), P, t0, dur)
        out[lab] = st
        print('%-46s depth %.4f  rms %.4f  rms_1h %.4f  median flux %.1f' % (lab, st['depth'], st['rms'], st['rms_1h'], np.nanmedian(f)), flush=True)

    sub = cube - static_nb[None]
    report('scene: target + static Gaia scene subtracted', lightcurve(np.column_stack([Atar, Apoly]), sub))
    report('scene + scene jitter derivatives', lightcurve(np.column_stack([Atar, dSx, dSy, Apoly]), sub))
    report('target only, no scene (as before)', lightcurve(np.column_stack([Atar, Apoly]), cube))
    json.dump(out, open('data/toi519_s61_scene_test.json', 'w'), indent=1)
