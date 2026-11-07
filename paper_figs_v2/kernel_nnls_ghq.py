"""SN 2020ghq: non-negative delta-function kernels fitted to bright-source stamps, with squared (L2) or absolute (L1, by
iteratively reweighted least squares) residuals, applied before frozen-model scene photometry."""
import numpy as np
from scipy.optimize import nnls
from scipy.ndimage import maximum_filter, binary_dilation
from scipy.signal import fftconvolve
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from psf_width_test import bump
from kernel_match_test import shifted
from tessreduce import scene_photom as sp_mod


def nn_kernels(r, size=7, n_sigma=20, exclude_radius=6, l1=False, n_irls=5):
    ref = np.nan_to_num(np.asarray(r.ref, float))
    h = size // 2
    offs = [(dy, dx) for dy in range(-h, h + 1) for dx in range(-h, h + 1)]
    cols = np.array([shifted(ref, dy, dx) for dy, dx in offs])
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    yy, xx = np.indices(ref.shape)
    sky_var = np.nanmedian(np.nanvar(r.flux, axis=0))
    peaks = (ref == maximum_filter(ref, 3)) & (ref > n_sigma * np.sqrt(sky_var))
    use = binary_dilation(peaks, np.ones((2 * (h + 2) + 1,) * 2, bool)) & np.isfinite(cols).all(0) & (np.hypot(xx - tx, yy - ty) > exclude_radius)
    A = np.column_stack([cols[:, use].T, np.ones(use.sum())])
    w0 = 1.0 / (np.clip(ref[use], 0, None) + sky_var)
    frames = r.flux + ref[None]
    k = np.full((len(frames), size, size), np.nan)
    b = np.zeros(len(frames))
    for i in range(len(frames)):
        d = frames[i][use]
        f = np.isfinite(d)
        if f.sum() < 10 * len(offs):
            continue
        w = w0[f].copy()
        for it in range(n_irls if l1 else 1):
            sw = np.sqrt(w)
            # background constant may be negative: split it into +/- non-negative columns
            Aw = np.column_stack([A[f] * sw[:, None], -A[f, -1:] * sw[:, None]])
            c, _ = nnls(Aw, d[f] * sw)
            if l1:
                res = np.abs(d[f] - Aw @ c / sw)
                w = w0[f] / np.maximum(res * np.sqrt(w0[f]), 1.0)
        k[i] = c[:len(offs)].reshape(size, size)
        b[i] = c[len(offs)] - c[len(offs) + 1]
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
    yy, xx = np.indices((7, 7)) - 3
    for lab, kw in (('as reduced', None), ('nn L2 7x7', dict(l1=False)), ('nn L1 7x7', dict(l1=True))):
        r.flux = orig if kw is None else nn_kernels(r, **kw)[0]
        if kw is not None:
            pass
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
    np.savez('data/compare_v2/sn2020ghq_kernel_nn.npz', t=t, **res)
