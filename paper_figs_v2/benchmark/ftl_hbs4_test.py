"""ftl reduced with high_bkg_smooth=4 (no kernel): save the cube and run the resampled-template prototype metrics on it."""
import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, reduce_quiet
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'
tess = make_tess(TPF, 'ftl', dict(kernel_match=False, high_bkg_smooth=4.0)); reduce_quiet(tess)
z = np.load('data/ftl_orbit_step.npz')
np.savez_compressed('data/ftl_hbs4.npz', t=np.asarray(tess.mjd, float), shift=np.nan_to_num(np.asarray(tess.shift, float)), flux=np.asarray(tess.flux, np.float32), ref=np.asarray(tess.ref, float),
                    err=(np.asarray(tess.eflux, np.float32) / np.asarray(tess.qe, np.float32)), bkg=np.asarray(tess.bkg, np.float32), real_mag=z['real_mag'], real_x=z['real_x'], real_y=z['real_y'])
print('saved data/ftl_hbs4.npz')
