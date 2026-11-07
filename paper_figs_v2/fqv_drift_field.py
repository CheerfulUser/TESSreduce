"""SN 2020fqv: residual image drift over orbit 1 at every compact bright source. For each source, regress the
difference stamps on the reference gradients per frame (diff ~ -ex dR/dx - ey dR/dy), then fit ex, ey trends."""
import numpy as np
import tessreduce as tr
from scipy.ndimage import maximum_filter
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    q = (t > 58930) & (t < 58937)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    ref = np.nan_to_num(r.ref)
    gy, gx = np.gradient(ref)
    pk = (ref == maximum_filter(ref, 7)) & (ref > 500)
    ys, xs = np.where(pk)
    good = (ys > 4) & (xs > 4) & (ys < ref.shape[0] - 5) & (xs < ref.shape[1] - 5)
    print(' x     y    ref   dex/dday   dey/dday  (px/day, orbit 1)')
    rows = []
    for y, x in zip(ys[good], xs[good]):
        s = np.s_[y - 2:y + 3, x - 2:x + 3]
        A = np.column_stack([-gx[s].ravel(), -gy[s].ravel(), np.ones(25)])
        D = r.flux[:, s[0], s[1]].reshape(len(t), -1)
        okf = np.isfinite(D).all(1) & q
        e = np.linalg.lstsq(A, D[okf].T, rcond=None)[0]
        sx, sy = np.polyfit(t[okf], e[0], 1)[0], np.polyfit(t[okf], e[1], 1)[0]
        rows.append((x, y, ref[y, x], sx, sy))
        print('%3d %4d %7.0f  %+.4f  %+.4f%s' % (x, y, ref[y, x], sx, sy, '   <- host nucleus' if np.hypot(x - xf, y - yf) < 3 else ''))
    a = np.array(rows)
    A = np.column_stack([np.ones(len(a)), a[:, 0] - 45, a[:, 1] - 45])
    for k, lab in [(3, 'x'), (4, 'y')]:
        c, res, *_ = np.linalg.lstsq(A, a[:, k], rcond=None)
        print('d e%s/dday = %+.4f %+.5f*(x-45) %+.5f*(y-45); scatter about plane %.4f, median %.4f' % (
            lab, *c, np.std(a[:, k] - A @ c), np.median(a[:, k])))
