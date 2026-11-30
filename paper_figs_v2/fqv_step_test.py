"""SN 2020fqv: is the MJD 58935.5 step at the SN only, or field-wide?"""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT

r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0)
t = r.mjd
b = (t > 58934.6) & (t < 58935.45)
a = (t > 58935.65) & (t < 58936.5)
xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
step = lambda f: np.nanmedian(f[a]) - np.nanmedian(f[b])
print('SN position (%.1f, %.1f)' % (xf, yf))
print('field median of difference images: step %+.3f' % step(np.nanmedian(r.flux, axis=(1, 2))))
print('median background model: step %+.2f' % step(np.nanmedian(r.bkg, axis=(1, 2))))
for dx, dy, lab in [(0, 0, 'SN'), (3, 0, 'host +3 col'), (-3, 0, 'host -3 col'), (0, 3, 'host +3 row'), (0, -3, 'host -3 row'),
                    (20, 20, 'off-host'), (-25, 15, 'off-host'), (25, -25, 'off-host')]:
    f, _ = r.scene_photometry(xf + dx, yf + dy, diff=True, snap='fixed', neighbours=False)
    print(f'{lab:12s} ({dx:+d},{dy:+d}): step {step(f):+.2f} e/s')
