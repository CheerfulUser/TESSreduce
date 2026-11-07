"""SN 2020fqv: absorb a PSF-width (focus) change with local reference-image terms in the scene design matrix."""
import numpy as np
import tessreduce as tr
from scipy.ndimage import laplace
from tessreduce import scene_photom as sp
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC


def scene(r, xf, yf, extra, size=9):
    xi, yi = int(np.round(xf)), int(np.round(yf))
    col = int(np.clip(r.column - int(r.size // 2) + xi + 45, 45, 2090))
    row = int(np.clip(r.row - int(r.size // 2) + yi + 1, 1, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    h = size // 2
    s = np.s_[yi - h:yi + h + 1, xi - h:xi + h + 1]
    A, _ = sp.build_design_matrix(prf, (size - 1) / 2, (xf - xi, yf - yi), [], size, poly_order=2)
    if extra:
        A = np.column_stack([A] + [m[s].ravel() for m in extra])
    return sp.fit_scene_lightcurve(r.flux[(slice(None),) + s], A)[0]


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.75) & (t < 58936.5)
    pre = t < 58937
    ref = np.nan_to_num(r.ref)
    for lab, ex in [('scene', []), ('+ref', [ref]), ('+laplacian', [laplace(ref)]), ('+ref+laplacian', [ref, laplace(ref)])]:
        f = scene(r, xf, yf, ex)
        q = pre & np.isfinite(f)
        p = np.polyfit(t[q], f[q], 1)
        print('%-16s step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f' % (lab, np.nanmedian(f[a]) - np.nanmedian(f[b]), p[0],
              np.std(f[q] - np.polyval(p, t[q])), np.nanpercentile(f, 99) - np.nanmedian(f[q])))
        np.save('data/fqv_variants/focus_%s.npy' % lab.replace('+', '_'), np.array([t, f]))
