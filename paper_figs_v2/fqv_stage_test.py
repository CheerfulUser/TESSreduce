"""SN 2020fqv: which pass-2 background stage creates the MJD 58935.5 step at the SN? (offline Gaia; package untouched)"""
import sys
import numpy as np
import tessreduce as tr
import tessreduce.tessreduce  # noqa: F401
from ref_gradient_test import TPF, CAT
from cdj_background_test import patch

if __name__ == '__main__':
    stage = sys.argv[1]
    if stage != 'none':
        patch(stage)
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0)
    t = r.mjd
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.65) & (t < 58936.5)
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed', neighbours=False)
    xi, yi = int(round(xf)), int(round(yf))
    bk = r.bkg[:, yi - 1:yi + 2, xi - 1:xi + 2].sum(axis=(1, 2))
    st = lambda v: np.nanmedian(v[a]) - np.nanmedian(v[b])
    print(f'disabled {stage:16s}: SN scene step {st(f):+.2f} e/s; 3x3 background-model step {st(bk):+.2f} e/s', flush=True)
