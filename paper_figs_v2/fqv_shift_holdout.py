"""SN 2020fqv: is the residual shift rigid? Fit per-frame (ex, ey) on even-indexed stars, test offsets on the odd ones."""
import numpy as np
import tessreduce as tr
from scipy.ndimage import maximum_filter
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC


def star_shifts(flux, gx, gy, stars, half=2):
    out = []
    for y, x in stars:
        s = np.s_[y - half:y + half + 1, x - half:x + half + 1]
        A = np.column_stack([-gx[s].ravel(), -gy[s].ravel(), np.ones((2 * half + 1) ** 2)])
        D = flux[:, s[0], s[1]].reshape(len(flux), -1)
        e = np.full((len(flux), 2), np.nan)
        f = np.isfinite(D).all(1)
        e[f] = np.linalg.lstsq(A, D[f].T, rcond=None)[0][:2].T
        out.append(e)
    return np.array(out)


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    ref = np.nan_to_num(r.ref)
    gy, gx = np.gradient(ref)
    pk = (ref == maximum_filter(ref, 7)) & (ref > 500)
    ys, xs = np.where(pk)
    ok = (ys > 4) & (xs > 4) & (ys < ref.shape[0] - 5) & (xs < ref.shape[1] - 5)
    stars = list(zip(ys[ok], xs[ok]))
    e = star_shifts(r.flux, gx, gy, stars)
    pre = (t > 58928) & (t < 58937)
    print('star (x,y)   ref   mean pre-SN ex, ey (px)   [nucleus marked]')
    for (y, x), ei in zip(stars, e):
        print('%3d %3d %7.0f   %+.4f %+.4f%s' % (x, y, ref[y, x], np.nanmean(ei[pre, 0]), np.nanmean(ei[pre, 1]),
              '   <- nucleus' if np.hypot(x - xf, y - yf) < 3 else ''))
    nuc = np.array([np.hypot(x - xf, y - yf) < 3 for y, x in stars])
    others = np.where(~nuc)[0]
    a, b = others[::2], others[1::2]
    ea, eb = np.nanmedian(e[a], 0), np.nanmedian(e[b], 0)
    for k, lab in [(0, 'x'), (1, 'y')]:
        print('e%s: half A vs half B per-frame rms diff %.4f px; nucleus minus all-stars per-frame rms %.4f, pre-SN mean diff %+.4f' % (
            lab, np.nanstd(ea[:, k] - eb[:, k]), np.nanstd(e[nuc][0][:, k] - np.nanmedian(e[~nuc], 0)[:, k]),
            np.nanmean((e[nuc][0][:, k] - np.nanmedian(e[~nuc], 0)[:, k])[pre])))
