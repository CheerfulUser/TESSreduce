"""SN 2020fqv: give neighbours PSF-derivative columns too, so a drifting compact host nucleus's shift residual is absorbed."""
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    n = r._scene_neighbour_cat()
    sel = (np.abs(n.x - xi) <= 4) & (np.abs(n.y - yi) <= 4) & (np.hypot(n.x - xf, n.y - yf) > 0.5)
    nb = list(zip(n.x[sel] - xi, n.y[sel] - yi))
    cut = r.flux[:, yi - 4:yi + 5, xi - 4:xi + 5]
    q = (t > 58930) & (t < 58937)
    for lab, kw in [('target derivatives', dict(derivatives_for='target')), ('all derivatives', dict(derivatives_for='all'))]:
        A, _ = sp.build_design_matrix(prf, 4.0, (xf - xi, yf - yi), nb, 9, poly_order=2, **kw)
        f = sp.fit_scene_lightcurve(cut, A)[0]
        ok = q & np.isfinite(f)
        print('%-20s step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f; orbit-1 slope %+.2f' % (
            (lab,) + metrics(t, f) + (np.polyfit(t[ok], f[ok], 1)[0],)), flush=True)
        np.save('data/fqv_variants/nbderiv_%s.npy' % kw['derivatives_for'], np.array([t, f]))
    mags = n.mag[sel].values
    b = int(np.argmin(mags))
    A, _ = sp.build_design_matrix(prf, 4.0, (xf - xi, yf - yi), nb, 9, poly_order=2)
    dx, dy = sp.prf_derivative_columns(prf, 4.0, nb[b][0], nb[b][1], 9)
    f = sp.fit_scene_lightcurve(cut, np.column_stack([A, dx, dy]))[0]
    ok = q & np.isfinite(f)
    print('%-20s step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f; orbit-1 slope %+.2f (mag %.1f)' % (
        ('nucleus derivatives',) + metrics(t, f) + (np.polyfit(t[ok], f[ok], 1)[0], mags[b])))
    np.save('data/fqv_variants/nbderiv_nucleus.npy', np.array([t, f]))
