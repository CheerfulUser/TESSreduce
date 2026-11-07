"""SN 2020fqv: light curve of the bright source 2 px below the SN, and Gaia sources at that position."""
import numpy as np
import pandas as pd
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_focus_test import scene

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    print('SN pixel', xf, yf, 'ra dec', r.ra, r.dec)
    g = pd.read_csv(CAT)
    gx, gy = r.wcs.all_world2pix(g.ra, g.dec, 0)
    near = np.hypot(gx - xf, gy - yf) < 5
    print(g[near].assign(dx=gx[near] - xf, dy=gy[near] - yf).to_string())
    np.set_printoptions(precision=1, suppress=True, linewidth=200)
    fs = scene(r, xf, yf, [])
    fn = scene(r, xf, yf + 2, [])
    for lo in np.arange(58930.5, 58938, 0.25):
        w = (t >= lo) & (t < lo + 0.25)
        print('%.2f  SN %7.1f  src(+2px) %7.1f' % (lo, np.nanmedian(fs[w]), np.nanmedian(fn[w])))
