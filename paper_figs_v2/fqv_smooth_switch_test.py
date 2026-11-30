"""SN 2020fqv: does Smooth_bkg's median<150 smoothing switch (sigma x4) create the step? Patched here only."""
import sys
import numpy as np
from copy import deepcopy
from scipy.ndimage import gaussian_filter
from skimage.restoration import inpaint
import tessreduce as tr
import tessreduce.tessreduce  # noqa: F401
from ref_gradient_test import TPF, CAT

trm = sys.modules['tessreduce.tessreduce']
_orig = trm.Smooth_bkg


def smooth_bkg_no_switch(data, gauss_smooth=0, interpolate=False, extrapolate=True):
    if interpolate or not (~np.isnan(data)).any():
        return _orig(data, gauss_smooth, interpolate, extrapolate)
    arr = np.ma.masked_invalid(deepcopy(data))
    if (~arr.mask).sum() <= 10:
        return np.zeros_like(data)
    estimate = inpaint.inpaint_biharmonic(data, arr.mask.astype(bool))
    return gaussian_filter(estimate, gauss_smooth) if gauss_smooth > 0 else estimate


trm.Smooth_bkg = smooth_bkg_no_switch
r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0)
t = r.mjd
b = (t > 58934.6) & (t < 58935.45)
a = (t > 58935.65) & (t < 58936.5)
xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed', neighbours=False)
xi, yi = int(round(xf)), int(round(yf))
bk = r.bkg[:, yi - 1:yi + 2, xi - 1:xi + 2].sum(axis=(1, 2))
st = lambda v: np.nanmedian(v[a]) - np.nanmedian(v[b])
pre = (t < 58937) & np.isfinite(f)
c = np.polyfit(t[pre], f[pre], 1)
print(f'no sigma switch: SN step {st(f):+.2f}, bkg-model step {st(bk):+.2f}, pre slope {c[0]:+.2f}, pre rms {np.std(f[pre] - np.polyval(c, t[pre])):.2f}')
np.save('data/fqv_variants/noswitch_scene.npy', np.array([t, f]))
