"""SN 2020fqv: spatial map of the MJD 58935.6 step in the background model, raw flux and difference image around the SN."""
import os
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT, OUT

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0)
    t = r.mjd
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.75) & (t < 58936.5)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    h = 8
    s = np.s_[yi - h:yi + h + 1, xi - h:xi + h + 1]
    step = lambda c: np.nanmedian(c[a][(slice(None),) + s], 0) - np.nanmedian(c[b][(slice(None),) + s], 0)
    dbkg, ddiff = step(r.bkg), step(r.flux)
    m = r.mask[s] if np.ndim(r.mask) == 2 else r.mask[0][s]
    np.savez(os.path.join(OUT, 'step_map.npz'), dbkg=dbkg, ddiff=ddiff, mask=m)
    np.set_printoptions(linewidth=250, precision=0, suppress=True)
    print('background-model step:\n', dbkg[4:13, 4:13])
    print('difference-image step:\n', ddiff[4:13, 4:13])
    print('mask:\n', m[4:13, 4:13].astype(int))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    free = (m == 0) & np.isfinite(ddiff) & (np.hypot(xx, yy) > 3)
    print('unmasked ring (r>3) median diff step %.2f, bkg step %.2f' % (np.nanmedian(ddiff[free]), np.nanmedian(dbkg[free])))
    print('host 3x3 diff step %.2f, bkg step %.2f' % (ddiff[7:10, 7:10].sum(), dbkg[7:10, 7:10].sum()))
