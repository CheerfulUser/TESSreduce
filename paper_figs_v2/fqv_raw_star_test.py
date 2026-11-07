"""SN 2020fqv: do bright stars change by ~1.7% at MJD 58935.6 in the raw TPF, or only after background subtraction?"""
import numpy as np
import tessreduce as tr
from scipy.ndimage import maximum_filter
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.75) & (t < 58936.5)
    ref = np.nan_to_num(r.ref)
    pk = (ref == maximum_filter(ref, 7)) & (ref > 800)
    ys, xs = np.where(pk)
    ys, xs = ys[(ys > 4) & (ys < ref.shape[0] - 5)], xs[(ys > 4) & (ys < ref.shape[0] - 5)]
    keep = (xs > 4) & (xs < ref.shape[1] - 5)
    ys, xs = ys[keep], xs[keep]
    import lightkurve as lk
    tp = lk.read(TPF)
    raw = np.asarray(tp.flux.value, dtype=float)[np.isin(tp.time.value + 56999.5, t) | (len(tp.time) == len(t))]
    print(raw.shape, r.flux.shape)
    bkg = r.bkg
    print('%d stars; ref peak, raw-sum change %%, (raw-bkg) change %%, local raw annulus change e/s/pix' % len(ys))
    for y, x in zip(ys, xs):
        s = np.s_[:, y - 2:y + 3, x - 2:x + 3]
        ann = np.concatenate([raw[:, y - 4, x - 4:x + 5], raw[:, y + 4, x - 4:x + 5], raw[:, y - 3:y + 4, x - 4], raw[:, y - 3:y + 4, x + 4]], 1)
        rs = np.nansum(raw[s], (1, 2))
        bs = np.nansum(raw[s] - bkg[s], (1, 2))
        st = lambda v: 100 * (np.nanmedian(v[a]) / np.nanmedian(v[b]) - 1)
        print('%7.0f  raw %+5.2f%%  raw-bkg %+5.2f%%  annulus %+6.2f' % (ref[y, x], st(rs), st(bs), np.nanmedian(np.nanmedian(ann[a], 1)) - np.nanmedian(np.nanmedian(ann[b], 1))))
