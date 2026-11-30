"""SN 2020ghq, sharp-PSF reference: the PSF change differs across the cutout, so the kernel applied at the target
must be the one that holds at the target's position, not the field average. Two ways:
  local   - non-negative kernel fitted only to bright-source stamps within R px of the target (target excluded);
  spatial - kernel elements vary as a polynomial in (x, y) across the cutout, fitted to all bright-source stamps
            (target excluded), evaluated at the target.
The kernel at the target is applied to the whole reference (the scene stamp is small)."""
import numpy as np
from scipy.optimize import nnls
from scipy.ndimage import maximum_filter, binary_dilation
from scipy.signal import fftconvolve
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from psf_width_test import bump
from psf_match_test import smooth_series
from kernel_match_test import shifted
from kernel_maskpix_ghq import mask_kernels
from tessreduce import scene_photom as sp_mod

PRE_SN = 58945.0
name = 'sn2020ghq'
r = setup(name)
t = r.mjd
tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
lo, hi = BASELINE[name]
orig_flux, orig_ref = r.flux.copy(), np.asarray(r.ref, float).copy()
frames = orig_flux + orig_ref[None]
yy7, xx7 = np.indices((7, 7)) - 3


def width(k):
    s = k.sum((1, 2))
    cx, cy = (k * xx7).sum((1, 2)) / s, (k * yy7).sum((1, 2)) / s
    return (k * xx7 ** 2).sum((1, 2)) / s - cx ** 2 + (k * yy7 ** 2).sum((1, 2)) / s - cy ** 2


# sharp reference, as in kernel_sharpref_ghq.py
_, k0 = mask_kernels(r, nonneg=True)
w0 = width(k0)
live = np.isfinite(w0) & (t < PRE_SN)
ref = np.nanmedian(frames[live & (w0 <= np.nanpercentile(w0[live], 10))], axis=0)
ref0 = np.nan_to_num(ref)
sky_var = np.nanmedian(np.nanvar(orig_flux, axis=0))
yy, xx = np.indices(ref.shape)
dist = np.hypot(xx - tx, yy - ty)


def bright_pixels(size, n_sigma=20, exclude_radius=6):
    h = size // 2
    peaks = (ref0 == maximum_filter(ref0, 3)) & (ref0 > n_sigma * np.sqrt(sky_var))
    use = binary_dilation(peaks, np.ones((2 * (h + 2) + 1,) * 2, bool)) & (dist > exclude_radius)
    use[:h + 1] = use[-h - 1:] = False
    use[:, :h + 1] = use[:, -h - 1:] = False
    return use, peaks


def local_kernels(size=7, radius=20):
    h = size // 2
    offs = [(dy, dx) for dy in range(-h, h + 1) for dx in range(-h, h + 1)]
    use, peaks = bright_pixels(size)
    use &= dist < radius
    cols = np.array([shifted(ref0, dy, dx)[use] for dy, dx in offs]).T
    w = np.sqrt(1.0 / (np.clip(ref0[use], 0, None) + sky_var))
    A = np.column_stack([cols, np.ones(use.sum()), -np.ones(use.sum())]) * w[:, None]
    k = np.full((len(frames), size, size), np.nan)
    for i in range(len(frames)):
        d = frames[i][use]
        f = np.isfinite(d)
        if f.sum() < 2 * len(offs):
            continue
        c, _ = nnls(A[f], d[f] * w[f])
        k[i] = c[:len(offs)].reshape(size, size)
    return k, use.sum(), (peaks & (dist < radius) & (dist > 6)).sum()


def spatial_kernels(size=5, order=1):
    h = size // 2
    offs = [(dy, dx) for dy in range(-h, h + 1) for dx in range(-h, h + 1)]
    use, peaks = bright_pixels(size)
    xs, ys = (xx[use] - tx) / ref.shape[1], (yy[use] - ty) / ref.shape[0]
    terms = [xs ** i * ys ** j for i in range(order + 1) for j in range(order + 1 - i)]  # term 0 = 1: value at target
    base = np.array([shifted(ref0, dy, dx)[use] for dy, dx in offs])
    A = np.column_stack([base[o] * p for o in range(len(offs)) for p in terms] + [np.ones(use.sum())])
    w = 1.0 / (np.clip(ref0[use], 0, None) + sky_var)
    AtW = A.T * w
    N = np.linalg.pinv(AtW @ A)
    D = np.where(np.isfinite(frames[:, use]), frames[:, use], 0).T
    coef = N @ (AtW @ D)
    k = coef[:-1].reshape(len(offs), len(terms), -1)[:, 0].T.reshape(-1, size, size)
    dead = ~np.isfinite(frames[:, use]).any(1)
    k[dead] = np.nan
    return k, use.sum(), peaks.sum()


def apply(k):
    return np.array([frames[i] - fftconvolve(ref0, k[i], mode='same') if np.isfinite(k[i]).all() else np.full_like(ref0, np.nan)
                     for i in range(len(frames))])


def smooth(k):
    n = k.shape[1]
    return np.stack([smooth_series(t, k[:, a, b], days=0.25) for a in range(n) for b in range(n)], 1).reshape(k.shape)


variants = [('as reduced', orig_ref, orig_flux)]
_, k_field = mask_kernels(type('R', (), dict(ref=ref, flux=frames - ref[None], mask=r.mask, wcs=r.wcs, ra=r.ra, dec=r.dec))(), nonneg=True)
variants.append(('field nn (previous)', ref, apply(smooth(k_field))))
for radius in (15, 25):
    k, npix, npk = local_kernels(radius=radius)
    print('local R=%d: %d pixels, %d sources; kernel width median %.4f' % (radius, npix, npk, np.nanmedian(width(k))), flush=True)
    variants.append(('local nn R%d' % radius, ref, apply(smooth(k))))
for order in (1, 2):
    k, npix, npk = spatial_kernels(order=order)
    print('spatial order %d: %d pixels, %d sources' % (order, npix, npk), flush=True)
    variants.append(('spatial 5x5 order %d' % order, ref, apply(smooth(k))))

auto = sp_mod.select_scene_model
frozen = {}
res = {}
for lab, ref_i, fl in variants:
    r.ref, r.flux = ref_i, fl
    if frozen:
        sp_mod.select_scene_model = lambda *a, **kw: (frozen['nb'], frozen['order'])
    f, _ = r.scene_photometry(tx, ty, diff=True, snap='fixed')
    sp_mod.select_scene_model = auto
    if not frozen:
        frozen = {'nb': list(r._scene_neighbours), 'order': r._scene_bkg_order}
    f = pre_zero(t, f, lo, hi)
    q = (t > lo) & (t < hi) & np.isfinite(f)
    p = np.polyfit(t[q], f[q], 1)
    win = lambda a, b: np.nanmedian(f[(t > a) & (t < b)])
    print('%-22s pre rms %.2f slope %+.2f bump %+.2f | orbit-2 start %+.2f  58946.2-47.1 %+.2f  58950-54 %+.2f' % (
        lab, np.std(f[q] - np.polyval(p, t[q])), p[0], bump(t, f), win(58941.3, 58942.3), win(58946.2, 58947.1), win(58950, 58954.5)), flush=True)
    res[lab.replace(' ', '_').replace('(', '').replace(')', '')] = f
r.ref, r.flux = orig_ref, orig_flux
np.savez('data/compare_v2/sn2020ghq_kernel_spatial.npz', t=t, **res)
