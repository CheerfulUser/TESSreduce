"""SN 2020ghq: non-negative kernels on the package source-mask pixels, smoothed in time with the edge-preserving
(1-D Kuwahara) filter so the slow PSF drift is kept, the snap at momentum dumps is kept, and per-frame kernel noise
is suppressed."""
import numpy as np
from scipy.signal import fftconvolve
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from psf_width_test import bump
from psf_match_test import smooth_series
from kernel_maskpix_ghq import mask_kernels
from tessreduce import scene_photom as sp_mod

name = 'sn2020ghq'
r = setup(name)
t = r.mjd
xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
lo, hi = BASELINE[name]
orig = r.flux.copy()
ref = np.nan_to_num(np.asarray(r.ref, float))
frames = orig + ref[None]
raw, k = mask_kernels(r, nonneg=True)
print('fit pixels after target exclusion:', ((np.asarray(r.mask) == 1)).sum(), flush=True)


def apply(ks):
    return np.array([frames[i] - fftconvolve(ref, ks[i], mode='same') if np.isfinite(ks[i]).all() else np.full_like(ref, np.nan)
                     for i in range(len(frames))])


variants = [('as reduced', orig), ('mask nn L2', raw)]
for days in (0.1, 0.25, 0.5):
    ks = np.stack([smooth_series(t, k[:, a, b], days=days) for a in range(7) for b in range(7)], 1).reshape(k.shape)
    variants.append(('smoothed %.2f d' % days, apply(ks)))
auto = sp_mod.select_scene_model
frozen = {}
res = {}
for lab, fl in variants:
    r.flux = fl
    if frozen:
        sp_mod.select_scene_model = lambda *a, **kw: (frozen['nb'], frozen['order'])
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    sp_mod.select_scene_model = auto
    if not frozen:
        frozen = {'nb': list(r._scene_neighbours), 'order': r._scene_bkg_order}
    f = pre_zero(t, f, lo, hi)
    q = (t > lo) & (t < hi) & np.isfinite(f)
    p = np.polyfit(t[q], f[q], 1)
    print('%-16s pre rms %.2f slope %+.2f bump %+.2f' % (lab, np.std(f[q] - np.polyval(p, t[q])), p[0], bump(t, f)), flush=True)
    res[lab.replace(' ', '_').replace('.', 'p')] = f
r.flux = orig
np.savez('data/compare_v2/sn2020ghq_kernel_smooth_excl.npz', t=t, k=k, **res)
