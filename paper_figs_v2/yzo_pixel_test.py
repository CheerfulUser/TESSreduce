"""SN 2020yzo: how does a single pixel 3 px from the SN move the SN flux by ~20 e/s? Reference cutout, scene
neighbours, the pixel's light curve, and the SN step with that pixel (or its column) excluded from the fit."""
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from neighbour_regression import gaia_csv

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
TPF = 'data/v1_tpf/sn2020yzo.fits'


def step(t, f):
    m = lambda a, b: np.nanmedian(f[(t > a) & (t < b)])
    return m(59164.9, 59165.6) - m(59164.0, 59164.8), m(59149.4, 59150.3) - 0.5 * (m(59148.5, 59149.3) + m(59150.4, 59151.2))


if __name__ == '__main__':
    d = np.load('data/sn2020yzo.npz', allow_pickle=True)
    r = tr.tessreduce(tpf=TPF, catalogue_path=gaia_csv('sn2020yzo', float(d['ra']), float(d['dec'])), calibrate=False,
                      plot=False, verbose=0, vector_path=VEC, quality_bitmask='default')
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    np.set_printoptions(linewidth=200, precision=0, suppress=True)
    print('ref 9x9 around SN (row = y):\n', r.ref[yi - 4:yi + 5, xi - 4:xi + 5])
    n = r._scene_neighbour_cat()
    sel = (np.abs(n.x - xi) <= 4) & (np.abs(n.y - yi) <= 4) & (np.hypot(n.x - xf, n.y - yf) > 0.5)
    print('neighbours (dx, dy from SN pixel, mag):', [(round(a - xi, 2), round(b - yi, 2), round(m, 1)) for a, b, m in zip(n.x[sel], n.y[sel], n.mag[sel])])
    py, px = yi - 3, xi + 1
    pix = r.flux[:, py, px]
    print('pixel (dx +1, dy -3) step: jump %+.1f, dip %+.1f' % step(t, pix))
    f0, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    print('package scene: jump %+.1f, dip %+.1f' % step(t, f0))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    nb = list(zip(n.x[sel] - xi, n.y[sel] - yi))
    cut = r.flux[:, yi - 4:yi + 5, xi - 4:xi + 5].copy()
    for lab, nbl, deriv in [('no neighbours', [], True), ('neighbours', nb, True), ('neighbours, no derivatives', nb, False)]:
        A, _ = sp.build_design_matrix(prf, 4.0, (xf - xi, yf - yi), nbl, 9, poly_order=2, include_psf_derivatives=deriv)
        for mlab, c in [('all pixels', cut), ('pixel masked', np.where(np.arange(81).reshape(9, 9)[None] == 1 * 9 + 5, np.nan, cut))]:
            f = sp.fit_scene_lightcurve(c, A, clip_sigma=None)[0]
            print('%-28s %-13s jump %+6.1f, dip %+6.1f' % (lab, mlab, *step(t, f)))
