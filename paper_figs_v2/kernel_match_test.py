"""Kernel matching by convolution (Bramich 2008 delta-function basis) before scene photometry.

Each frame F_t is modelled as K_t * R + b_t, with K_t a size x size delta-function kernel whose sum is fixed to 1
(no transparency change in space), so the difference is linear in the kernel:
    F_t - R = sum_k c_k,t (shift_k(R) - R) + b_t.
The design matrix depends only on the reference, so one normal-equation solve gives every frame's kernel. All
pixels outside the target's neighbourhood are used, weighted by the inverse reference variance (sky + source).
The matched difference is F_t - (K_t * R + b_t) + b_t (the background term is left to the scene photometry).

Compared with the package's Powell L1 delta kernel (kernel_match=True) under frozen scene neighbours/order."""
import sys
import numpy as np
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from neighbour_rule_test import DEFECTS
from psf_width_test import bump


def shifted(img, dy, dx):
    out = np.full_like(img, np.nan)
    ny, nx = img.shape
    out[max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)] = img[max(-dy, 0):ny - max(dy, 0), max(-dx, 0):nx - max(dx, 0)]
    return out


def linear_kernels(r, size=5, exclude_radius=6, n_clip=3, n_sigma=20):
    ref = np.asarray(r.ref, float)
    frames = r.flux + ref[None]
    h = size // 2
    offs = [(dy, dx) for dy in range(-h, h + 1) for dx in range(-h, h + 1) if (dy, dx) != (0, 0)]
    cols = np.array([shifted(ref, dy, dx) - ref for dy, dx in offs])
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    yy, xx = np.indices(ref.shape)
    use = np.isfinite(cols).all(0) & np.isfinite(ref) & (np.hypot(xx - tx, yy - ty) > exclude_radius)
    live = np.isfinite(r.flux).any(axis=(1, 2))
    use &= np.isfinite(r.flux[live]).sum(0) > 0.9 * live.sum()
    sky_var = np.nanmedian(np.nanvar(r.flux, axis=0))
    # the kernel is constrained only where there is PSF signal: stamps around bright reference sources (peak above
    # n_sigma x the frame-to-frame sky noise); overlapping stamps of clustered sources merge into one region
    from scipy.ndimage import maximum_filter, binary_dilation
    peaks = (ref == maximum_filter(np.nan_to_num(ref), 3)) & (ref > n_sigma * np.sqrt(sky_var))
    use &= binary_dilation(peaks, np.ones((2 * (h + 2) + 1,) * 2, bool))
    w = 1.0 / (np.clip(ref, 0, None) + sky_var)
    for _ in range(n_clip):
        A = np.column_stack([cols[:, use].T, np.ones(use.sum())])
        AtW = A.T * w[use]
        N = np.linalg.pinv(AtW @ A)
        D = np.nan_to_num(r.flux[:, use]).T
        coef = N @ (AtW @ D)
        resid = D - A @ coef
        # pixels whose residual is persistently large (variable stars, saturation bleeds) are dropped
        pix_rms = np.sqrt(np.mean(resid ** 2 * w[use][:, None], axis=1))
        bad = pix_rms > np.median(pix_rms) + 5 * 1.4826 * np.median(np.abs(pix_rms - np.median(pix_rms)))
        if not bad.any():
            break
        idx = np.flatnonzero(use)
        use.flat[idx[bad]] = False
    matched = r.flux - np.einsum('kt,kyx->tyx', coef[:-1], np.nan_to_num(cols))
    k = np.zeros((len(r.flux), size, size))
    for j, (dy, dx) in enumerate(offs):
        k[:, h + dy, h + dx] = coef[j]
    k[:, h, h] = 1 - coef[:-1].sum(0)
    return matched, k, use.sum(), peaks.sum()


if __name__ == '__main__':
    from tessreduce import scene_photom as sp_mod
    for name in sys.argv[1:] or ['sn2020ghq', 'sn2020fqv', 'sn2020cdj', 'sn2020adw', 'sn2020yzo']:
        r = setup(name)
        t = r.mjd
        xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
        lo, hi = BASELINE[name]
        orig = r.flux.copy()
        variants = [('as reduced', lambda: orig)]
        for size in (3, 5, 7):
            variants.append(('bright-src %dx%d' % (size, size), lambda s=size: linear_kernels(r, size=s)[0]))

        def powell():
            r.flux = orig.copy()
            r.parallel = True
            r.kernel_matching(size=7, diff=True)
            return r.flux
        auto_select = sp_mod.select_scene_model
        frozen = {}
        res = {}
        for lab, make in variants:
            r.flux = orig
            fl = make()
            r.flux = fl
            if frozen:
                sp_mod.select_scene_model = lambda *args, **kw: (frozen['nb'], frozen['order'])
            f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
            sp_mod.select_scene_model = auto_select
            if not frozen:
                frozen = {'nb': list(r._scene_neighbours), 'order': r._scene_bkg_order}
            f = pre_zero(t, f, lo, hi)
            q = (t > lo) & (t < hi) & np.isfinite(f)
            p = np.polyfit(t[q], f[q], 1)
            extra = DEFECTS[name](t, f) if name in ('sn2020yzo', 'sn2020fqv') else {}
            if name == 'sn2020ghq':
                extra = {'bump': bump(t, f)}
            print('%-10s %-20s pre rms %.2f slope %+.2f peak %.0f  %s' % (
                name, lab, np.std(f[q] - np.polyval(p, t[q])), p[0], np.nanpercentile(f, 99),
                '  '.join('%s %+6.2f' % kv for kv in extra.items())), flush=True)
            res[lab.replace(' ', '_')] = f
        r.flux = orig
        np.savez('data/compare_v2/%s_kernelmatch_bright.npz' % name, t=t, **res)
