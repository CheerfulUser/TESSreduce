"""SN 2020fqv: what happens at MJD ~58945 (early orbit 2)? Light curve, background, shifts, residual shifts and
quality flags around the feature, from the default-bitmask reduction."""
import numpy as np
import lightkurve as lk
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC, quality_bitmask='default')
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    e = r.residual_shifts()
    blev = np.nanmedian(r.bkg[:, yi - 4:yi + 5, xi - 4:xi + 5], (1, 2))
    tp = lk.read(TPF, quality_bitmask='none')
    q = dict(zip(np.round(tp.time.value + 56999.5, 4), np.asarray(tp.quality)))
    qual = np.array([q.get(round(x, 4), -1) for x in t])
    w = (t > 58941) & (t < 58949)
    print('  MJD      SN     bkg/px   shift_r  shift_c   res_ex   res_ey  quality')
    for k in np.where(w)[0][::2]:
        print('%.3f %7.1f %8.1f %+.4f %+.4f %+.4f %+.4f %6d' % (t[k], f[k], blev[k], r.shift[k, 0], r.shift[k, 1], e[k, 0], e[k, 1], qual[k]))
    np.savez('data/fqv_variants/orbit2.npz', t=t, f=f, blev=blev, shift=r.shift, e=e, qual=qual)
