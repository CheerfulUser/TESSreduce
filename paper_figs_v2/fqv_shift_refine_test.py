"""SN 2020fqv: per-frame global residual shift from all bright compact sources (target region excluded), removed
from the difference images to first order (diff + ex dR/dx + ey dR/dy). Package scene photometry before/after."""
import numpy as np
import tessreduce as tr
from scipy.ndimage import maximum_filter
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics


def residual_shifts(flux, ref, xf, yf, rexcl=6, half=2):
    ref = np.nan_to_num(ref)
    gy, gx = np.gradient(ref)
    pk = (ref == maximum_filter(ref, 7)) & (ref > 500)
    ys, xs = np.where(pk)
    ok = (ys > half + 2) & (xs > half + 2) & (ys < ref.shape[0] - half - 3) & (xs < ref.shape[1] - half - 3) & (np.hypot(xs - xf, ys - yf) > rexcl)
    pix = np.zeros(ref.shape, bool)
    for y, x in zip(ys[ok], xs[ok]):
        pix[y - half:y + half + 1, x - half:x + half + 1] = True
    # each stamp gets its own constant; the shift is shared
    lab = np.zeros(ref.shape, int)
    for k, (y, x) in enumerate(zip(ys[ok], xs[ok])):
        lab[y - half:y + half + 1, x - half:x + half + 1] = k
    L = np.eye(ok.sum())[lab[pix]]
    A = np.column_stack([-gx[pix], -gy[pix], L])
    e = np.full((len(flux), 2), np.nan)
    for i in range(len(flux)):
        d = flux[i][pix]
        f = np.isfinite(d)
        if f.sum() > 50:
            e[i] = np.linalg.lstsq(A[f], d[f], rcond=None)[0][:2]
    return e, gx, gy, ok.sum()


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    q = (t > 58930) & (t < 58937)
    f0, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    e, gx, gy, n = residual_shifts(r.flux, r.ref, xf, yf)
    ok = q & np.isfinite(e[:, 0])
    print('%d sources; residual shift drift orbit 1: ex %+.4f, ey %+.4f px/day; per-frame rms ex %.4f ey %.4f' % (
        n, np.polyfit(t[ok], e[ok, 0], 1)[0], np.polyfit(t[ok], e[ok, 1], 1)[0], np.nanstd(e[:, 0]), np.nanstd(e[:, 1])))
    r.flux = r.flux + np.nan_to_num(e[:, 0])[:, None, None] * gx + np.nan_to_num(e[:, 1])[:, None, None] * gy
    f1, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    for lab, f in [('before', f0), ('after', f1)]:
        okf = q & np.isfinite(f)
        print('%-7s step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f; orbit-1 slope %+.2f' % (
            (lab,) + metrics(t, f) + (np.polyfit(t[okf], f[okf], 1)[0],)))
    np.save('data/fqv_variants/shiftrefine.npy', np.array([t, f0, f1, e[:, 0], e[:, 1]]))
