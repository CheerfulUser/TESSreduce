"""SN 2020fqv: what limits the scene-photometry scatter? Noise floor, then fit variants (weighting, stamp size,
background order, derivative columns) on the refined-shift reduction."""
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics

PRE = (58930, 58937)


def design(r, prf, xf, yf, size, poly, deriv):
    xi, yi = int(round(xf)), int(round(yf))
    h = size // 2
    n = r._scene_neighbour_cat()
    sel = (np.abs(n.x - xi) <= h) & (np.abs(n.y - yi) <= h) & (np.hypot(n.x - xf, n.y - yf) > 0.5)
    nb = list(zip(n.x[sel] - xi, n.y[sel] - yi))
    A, _ = sp.build_design_matrix(prf, (size - 1) / 2, (xf - xi, yf - yi), nb, size, poly_order=poly, include_psf_derivatives=deriv)
    return A, np.s_[:, yi - h:yi + h + 1, xi - h:xi + h + 1]


def solve(cut, A, w=None):
    D = cut.reshape(len(cut), -1)
    good = np.isfinite(D).all(0)
    Ag, Dg = A[good], D[:, good]
    if w is not None:
        sw = np.sqrt(w.ravel()[good])
        Ag, Dg = Ag * sw[:, None], Dg * sw[None]
    c = np.linalg.lstsq(Ag, Dg.T, rcond=None)[0]
    return c[0]


def detrended_rms(t, f):
    q = (t > PRE[0]) & (t < PRE[1]) & np.isfinite(f)
    p = np.polyfit(t[q], f[q], 2)
    return np.std(f[q] - np.polyval(p, t[q])), 1.4826 * np.median(np.abs(np.diff(f[q]))) / np.sqrt(2)


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    texp = np.nanmedian(np.diff(t)) * 86400 * 0.8 * 0.99  # FFI: 80% duty cycle, cosmic-ray mitigation
    sky = np.nanmedian(r.bkg[(t > PRE[0]) & (t < PRE[1])], 0)
    rn2 = (10.0 ** 2) * texp / 2.0  # ~10 e- read noise per 2 s readout
    print('effective exposure %.0f s' % texp)
    print('%-34s %8s %8s' % ('variant', 'rms', 'pt-pt'))
    rows = []
    for size in [7, 9, 11]:
        for poly in [0, 1, 2]:
            for deriv in [True, False]:
                for weighted in [False, True]:
                    A, s = design(r, prf, xf, yf, size, poly, deriv)
                    cut = r.flux[s]
                    var = (np.clip(r.ref[s[1:]], 0, None) + sky[s[1:]]) * texp + rn2  # counts^2 per frame
                    w = texp ** 2 / var if weighted else None
                    f = solve(cut, A, w)
                    rms, p2p = detrended_rms(t, f)
                    m = metrics(t, f)
                    lab = 'size %d poly %d deriv %d weight %d' % (size, poly, deriv, weighted)
                    rows.append((lab, rms, p2p, m[3]))
                    print('%-34s %8.2f %8.2f   peak %.0f' % (lab, rms, p2p, m[3]), flush=True)
                    if size == 9 and poly == 2 and deriv and not weighted:
                        # photon/read-noise floor for this design, propagated through the unweighted solve
                        g = np.isfinite(cut.reshape(len(cut), -1)).all(0)
                        P = np.linalg.pinv(A[g])[0]
                        floor = np.sqrt(np.sum(P ** 2 * var.ravel()[g])) / texp
                        print('   -> photon+read-noise floor for this fit %.2f e/s' % floor)
                    if size == 9 and poly == 2 and deriv and weighted:
                        g = np.isfinite(cut.reshape(len(cut), -1)).all(0)
                        Aw = A[g] * np.sqrt(w.ravel()[g])[:, None]
                        floor = np.sqrt(np.linalg.inv(Aw.T @ Aw)[0, 0])
                        print('   -> photon+read-noise floor for weighted fit %.2f e/s' % floor)
