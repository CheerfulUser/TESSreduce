"""SN 2020ghq: delta-function kernels fitted only on the package source-mask pixels (mask == 1), as the package
kernel_matching does: linear (sum fixed to 1) and non-negative L1, vs frozen-model scene photometry."""
import numpy as np
from scipy.optimize import nnls
from scipy.signal import fftconvolve
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from psf_width_test import bump
from kernel_match_test import shifted
from tessreduce import scene_photom as sp_mod


def mask_kernels(r, size=7, nonneg=False, l1=False, exclude_radius=6):
    ref = np.nan_to_num(np.asarray(r.ref, float))
    h = size // 2
    offs = [(dy, dx) for dy in range(-h, h + 1) for dx in range(-h, h + 1)]
    cols = np.array([shifted(ref, dy, dx) for dy, dx in offs])
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    yy, xx = np.indices(ref.shape)
    # the target (and its host) must not constrain the kernel, or its variability is absorbed into the template
    use = (np.asarray(r.mask) == 1) & np.isfinite(cols).all(0) & (np.hypot(xx - tx, yy - ty) > exclude_radius)
    frames = r.flux + ref[None]
    A = cols[:, use].T
    k = np.full((len(frames), size, size), np.nan)
    for i in range(len(frames)):
        d = frames[i][use]
        f = np.isfinite(d)
        if f.sum() < len(offs) + 5:
            continue
        w = np.ones(f.sum())
        for it in range(5 if l1 else 1):
            sw = np.sqrt(w)
            if nonneg:
                c, _ = nnls(A[f] * sw[:, None], d[f] * sw)
            else:
                c = np.linalg.lstsq(A[f] * sw[:, None], d[f] * sw, rcond=None)[0]
            if l1:
                w = 1.0 / np.maximum(np.abs(d[f] - A[f] @ c), 1e-3 * np.median(np.abs(d[f])))
        k[i] = c.reshape(size, size)
    matched = np.array([frames[i] - fftconvolve(ref, k[i], mode='same') if np.isfinite(k[i]).all() else np.full_like(ref, np.nan)
                        for i in range(len(frames))])
    return matched, k


if __name__ == '__main__':
    name = 'sn2020ghq'
    r = setup(name)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    lo, hi = BASELINE[name]
    orig = r.flux.copy()
    auto = sp_mod.select_scene_model
    frozen = {}
    res = {}
    for lab, kw in (('as reduced', None), ('mask L2', dict()), ('mask nn L2', dict(nonneg=True)), ('mask nn L1', dict(nonneg=True, l1=True))):
        r.flux = orig if kw is None else mask_kernels(r, **kw)[0]
        if frozen:
            sp_mod.select_scene_model = lambda *a, **k: (frozen['nb'], frozen['order'])
        f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
        sp_mod.select_scene_model = auto
        if not frozen:
            frozen = {'nb': list(r._scene_neighbours), 'order': r._scene_bkg_order}
        f = pre_zero(t, f, lo, hi)
        q = (t > lo) & (t < hi) & np.isfinite(f)
        p = np.polyfit(t[q], f[q], 1)
        print('%-12s pre rms %.2f slope %+.2f bump %+.2f' % (lab, np.std(f[q] - np.polyval(p, t[q])), p[0], bump(t, f)), flush=True)
        res[lab.replace(' ', '_')] = f
        r.flux = orig
    np.savez('data/compare_v2/sn2020ghq_kernel_mask.npz', t=t, **res)
