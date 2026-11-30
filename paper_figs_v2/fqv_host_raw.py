"""SN 2020fqv: raw TPF step map around the host vs background-model step (MJD 58935.6)."""
import numpy as np
import lightkurve as lk
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    tp = lk.read(TPF)
    raw = np.asarray(tp.flux.value, dtype=float)[np.isin(np.round(tp.time.value + 56999.5, 5), np.round(t, 5))]
    print(raw.shape, r.flux.shape)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    s = np.s_[yi - 4:yi + 5, xi - 4:xi + 5]
    np.set_printoptions(linewidth=250, precision=1, suppress=True)
    for lo, hi, lab in [(58935.45, 58935.75, 'step'), (58933.0, 58934.0, 'control 58933-58934'), (58936.5, 58937.0, 'control 58936.5')]:
        b = (t > lo - 0.85) & (t < lo)
        a = (t > hi) & (t < hi + 0.75)
        st = lambda c: np.nanmedian(c[a], 0)[s] - np.nanmedian(c[b], 0)[s]
        print(lab, '\nraw step:\n', st(raw), '\nraw - bkg-model step:\n', st(raw) - st(r.bkg), '\ndiff step:\n', st(r.flux))
    print('ref:\n', r.ref[s])
