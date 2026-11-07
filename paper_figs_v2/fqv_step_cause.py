"""SN 2020fqv: is the 58935.6 step a PSF/pointing change at the stars? Reference cutout, shifts and field-wide step vs star brightness."""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0)
    t = r.mjd
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.75) & (t < 58936.5)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    np.set_printoptions(linewidth=250, precision=0, suppress=True)
    print('SN at', xf, yf)
    print('ref:\n', r.ref[yi - 4:yi + 5, xi - 4:xi + 5])
    w = (t > 58935.3) & (t < 58936.0)
    for k in np.where(w)[0]:
        print('%.3f shift row %+.3f col %+.3f  q %s' % (t[k], r.shift[k, 0], r.shift[k, 1], r.tpf.quality[k] if hasattr(r, 'tpf') and r.tpf is not None else '-'))
    d = np.nanmedian(r.flux[a], 0) - np.nanmedian(r.flux[b], 0)
    ref = r.ref
    gy, gx = np.gradient(ref)
    ok = np.isfinite(d) & np.isfinite(ref)
    A = np.column_stack([ref[ok], gx[ok], gy[ok], np.ones(ok.sum())])
    c = np.linalg.lstsq(A, d[ok], rcond=None)[0]
    print('field fit d = %.4f*ref + %.3f*dR/dx + %.3f*dR/dy + %.2f' % tuple(c))
    bright = ok & (ref > 2000)
    print('bright px (%d): median step/ref %.4f' % (bright.sum(), np.nanmedian(d[bright] / ref[bright])))
