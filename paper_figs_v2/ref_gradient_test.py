"""Test adding reference-image gradient columns to the scene-photometry design matrix (SN 2020fqv, offline Gaia).

A small residual shift (ex, ey) of the static scene leaves diff ~ -(ex dR/dx + ey dR/dy). Adding dR/dx and
dR/dy of the reference cutout as two linear columns lets the per-frame solve absorb it, while the SN PRF
(even) stays nearly orthogonal to the gradients (odd).
"""
import os
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp

TPF = '/Users/rridden/Documents/work/data/tess/2020fqv.fits'
HERE = os.path.dirname(os.path.abspath(__file__))
CAT = os.path.join(HERE, 'data', 'fqv_variants', 'gaia_fqv.csv')
OUT = os.path.join(HERE, 'data', 'fqv_variants')
PRE = 58937.0


def scene(r, xf, yf, size=9, ref_gradient=False):
    xi, yi = int(np.round(xf)), int(np.round(yf))
    col = int(np.clip(r.column - int(r.size // 2) + xi + 45, 45, 2090))
    row = int(np.clip(r.row - int(r.size // 2) + yi + 1, 1, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    h = size // 2
    cut = r.flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1]
    A, _ = sp.build_design_matrix(prf, (size - 1) / 2, (xf - xi, yf - yi), [], size, poly_order=2)
    if ref_gradient:
        gy, gx = np.gradient(r.ref)
        A = np.column_stack([A, gx[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel(), gy[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()])
    f, e, _ = sp.fit_scene_lightcurve(cut, A)
    return f, e


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    t = r.mjd
    pre = (t < PRE) & (np.nansum(np.abs(r.flux), axis=(1, 2)) > 0)
    for lab, kw in [('scene', {}), ('scene + ref gradient', dict(ref_gradient=True))]:
        f, e = scene(r, xf, yf, **kw)
        ok = pre & np.isfinite(f)
        c = np.polyfit(t[ok], f[ok], 1)
        post = (t > 58946) & np.isfinite(f)
        print(f'{lab:22s} pre slope {c[0]:+.2f} cts/d, detrended rms {np.std(f[ok] - np.polyval(c, t[ok])):.2f}, '
              f'median post-gap flux {np.nanmedian(f[post]) - np.nanmedian(f[ok]):.1f}')
        np.save(os.path.join(OUT, f'lc_{lab.replace(" ", "").replace("+", "_")}.npy'), np.array([t, f, e]))
