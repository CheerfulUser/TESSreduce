"""SN 2020ghq: reference built from the sharpest-PSF pre-explosion frames, so every frame is broader and a
non-negative kernel (broadening only) is the right model. Frame sharpness = second moment (x + y variance) of the
non-negative kernel matching the original reference to that frame. Variants: new reference alone, and new
reference + non-negative source-pixel kernels (target excluded), raw and time-smoothed."""
import numpy as np
from scipy.signal import fftconvolve
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from psf_width_test import bump
from psf_match_test import smooth_series
from kernel_maskpix_ghq import mask_kernels
from tessreduce import scene_photom as sp_mod

PRE_SN = 58945.0
FRAC = 0.1

name = 'sn2020ghq'
r = setup(name)
t = r.mjd
xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
lo, hi = BASELINE[name]
orig_flux, orig_ref = r.flux.copy(), np.asarray(r.ref, float).copy()
frames = orig_flux + orig_ref[None]
yy, xx = np.indices((7, 7)) - 3


def width(k):
    s = k.sum((1, 2))
    cx, cy = (k * xx).sum((1, 2)) / s, (k * yy).sum((1, 2)) / s
    return (k * xx ** 2).sum((1, 2)) / s - cx ** 2 + (k * yy ** 2).sum((1, 2)) / s - cy ** 2


_, k0 = mask_kernels(r, nonneg=True)
w0 = width(k0)
live = np.isfinite(w0) & (t < PRE_SN)
sharp = live & (w0 <= np.nanpercentile(w0[live], 100 * FRAC))
new_ref = np.nanmedian(frames[sharp], axis=0)
print('sharp frames %d of %d pre-SN; kernel width median all %.4f, chosen %.4f' % (sharp.sum(), live.sum(), np.nanmedian(w0[live]), np.nanmedian(w0[sharp])), flush=True)
print('chosen frame times: %s' % np.round(np.percentile(t[sharp], [0, 25, 50, 75, 100]), 2), flush=True)

r.ref = new_ref
r.flux = frames - new_ref[None]
base_flux = r.flux.copy()
raw, k1 = mask_kernels(r, nonneg=True)
w1 = width(k1)
print('new-ref kernel width: median %.4f, 5th pct %.4f, min %.4f' % (np.nanmedian(w1), np.nanpercentile(w1, 5), np.nanmin(w1)), flush=True)
ks = np.stack([smooth_series(t, k1[:, a, b], days=0.25) for a in range(7) for b in range(7)], 1).reshape(k1.shape)
smooth = np.array([frames[i] - fftconvolve(np.nan_to_num(new_ref), ks[i], mode='same') if np.isfinite(ks[i]).all() else np.full_like(new_ref, np.nan)
                   for i in range(len(frames))])

auto = sp_mod.select_scene_model
frozen = {}
res = {}
for lab, ref_i, fl in (('as reduced', orig_ref, orig_flux), ('sharp ref only', new_ref, base_flux),
                       ('sharp ref + kernel', new_ref, raw), ('sharp ref + kernel 0.25 d', new_ref, smooth)):
    r.ref, r.flux = ref_i, fl
    if frozen:
        sp_mod.select_scene_model = lambda *a, **kw: (frozen['nb'], frozen['order'])
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    sp_mod.select_scene_model = auto
    if not frozen:
        frozen = {'nb': list(r._scene_neighbours), 'order': r._scene_bkg_order}
    f = pre_zero(t, f, lo, hi)
    q = (t > lo) & (t < hi) & np.isfinite(f)
    p = np.polyfit(t[q], f[q], 1)
    win = lambda a, b: np.nanmedian(f[(t > a) & (t < b)])
    print('%-26s pre rms %.2f slope %+.2f bump %+.2f | orbit-2 start %+.2f  58946.2-47.1 %+.2f  58950-54 %+.2f' % (
        lab, np.std(f[q] - np.polyval(p, t[q])), p[0], bump(t, f), win(58941.3, 58942.3), win(58946.2, 58947.1), win(58950, 58954.5)), flush=True)
    res[lab.replace(' ', '_').replace('.', 'p').replace('+', 'plus')] = f
r.ref, r.flux = orig_ref, orig_flux
np.savez('data/compare_v2/sn2020ghq_kernel_sharpref.npz', t=t, w0=w0, w1=w1, sharp=sharp, **res)
