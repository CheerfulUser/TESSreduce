"""SN 2020fqv: fit the variable host nucleus (Gaia, 1.4 px from the SN) as a free scene component."""
import numpy as np
import pandas as pd
import tessreduce as tr
from tessreduce import scene_photom as sp
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics


def scene_nb(r, xf, yf, nb, size=9):
    xi, yi = int(np.round(xf)), int(np.round(yf))
    col = int(np.clip(r.column - int(r.size // 2) + xi + 45, 45, 2090))
    row = int(np.clip(r.row - int(r.size // 2) + yi + 1, 1, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    h = size // 2
    s = np.s_[:, yi - h:yi + h + 1, xi - h:xi + h + 1]
    nbd = [(x - xi, y - yi) for x, y in nb]
    A, info = sp.build_design_matrix(prf, (size - 1) / 2, (xf - xi, yf - yi), nbd, size, poly_order=2)
    f, e, c = sp.fit_scene_lightcurve(r.flux[s], A)
    return f, c


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    g = pd.read_csv(CAT)
    gx, gy = r.wcs.all_world2pix(g.ra, g.dec, 0)
    d = np.hypot(gx - xf, gy - yf)
    nuc = [(gx[1], gy[1])] if False else [(gx[d.argsort()[1]], gy[d.argsort()[1]])]
    inst = [(x, y) for x, y, dd in zip(gx, gy, d) if 0.5 < dd and abs(x - xf) < 4.5 and abs(y - yf) < 4.5]
    for lab, nb in [('no neighbours', []), ('nucleus only', nuc), ('all Gaia in stamp', inst)]:
        f, c = scene_nb(r, xf, yf, nb)
        print('%-20s step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f' % ((lab,) + metrics(t, f)), flush=True)
        np.save('data/fqv_variants/nb_%s.npy' % lab.replace(' ', '_'), np.array([t, f]))
    print('nucleus at', nuc, 'stamp neighbours', len(inst))
