"""SN 2020fqv with TESSVectors (full temporal background model): does the MJD 58935.6 step survive?"""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.75) & (t < 58936.5)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    d = np.nanmedian(r.flux[a], 0) - np.nanmedian(r.flux[b], 0)
    ok = np.isfinite(d) & np.isfinite(r.ref)
    c = np.linalg.lstsq(np.column_stack([r.ref[ok], np.ones(ok.sum())]), d[ok], rcond=None)[0]
    pre = (t < 58937) & np.isfinite(f)
    p = np.polyfit(t[pre], f[pre], 1)
    print('step %+.2f e/s; field step = %.4f*ref; pre slope %+.2f, rms %.2f' % (np.nanmedian(f[a]) - np.nanmedian(f[b]), c[0], p[0], np.std(f[pre] - np.polyval(p, t[pre]))))
    np.save('data/fqv_variants/vectors_scene.npy', np.array([t, f]))
