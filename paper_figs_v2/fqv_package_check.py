"""SN 2020fqv: check the package scene photometry (diff_lc) now deblends the host nucleus without calibration."""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    m = r._mask_cat
    near = np.hypot(m['x'] - xf, m['y'] - yf) < 4.5
    print('mask catalogue: %d sources, %d within 4.5 px of the SN\n' % (len(m), near.sum()), m[near].assign(dx=m.x[near] - xf, dy=m.y[near] - yf).to_string())
    lc, _ = r.diff_lc(plot=False)
    print('package diff_lc   step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f' % metrics(lc[0], lc[1]))
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed', neighbours=False)
    print('neighbours=False  step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f' % metrics(r.mjd, f))
    np.save('data/fqv_variants/package_scene.npy', np.array([lc[0], lc[1]]))
