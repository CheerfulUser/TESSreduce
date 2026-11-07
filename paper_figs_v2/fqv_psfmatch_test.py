"""SN 2020fqv: per-frame PSF-change correction. Each difference frame is fitted on the field (SN region excluded)
as a sum of convolution bases of the reference (ref * (G_sigma - delta), gradients, scale), then the model is subtracted.
A convolution basis predicts how the extended host responds to the same PSF change as the stars."""
import numpy as np
import tessreduce as tr
from scipy.ndimage import gaussian_filter
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_focus_test import scene


def bases(ref, sigmas):
    gy, gx = np.gradient(ref)
    return [ref, gx, gy] + [gaussian_filter(ref, s) - ref for s in sigmas]


def psf_correct(r, xf, yf, sigmas, rexcl=6):
    ref = np.nan_to_num(r.ref)
    B = bases(ref, sigmas)
    yy, xx = np.mgrid[:ref.shape[0], :ref.shape[1]]
    use = (np.hypot(xx - xf, yy - yf) > rexcl) & np.isfinite(r.ref)
    use[:3], use[-3:], use[:, :3], use[:, -3:] = False, False, False, False
    A = np.column_stack([b[use] for b in B] + [np.ones(use.sum())])
    flux = r.flux.copy()
    for i in range(len(flux)):
        d = flux[i][use]
        ok = np.isfinite(d)
        if ok.sum() < 100:
            continue
        c = np.linalg.lstsq(A[ok], d[ok], rcond=None)[0]
        flux[i] = flux[i] - sum(ci * b for ci, b in zip(c[:-1], B))
    return flux


def metrics(t, f):
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.75) & (t < 58936.5)
    q = (t < 58937) & np.isfinite(f)
    p = np.polyfit(t[q], f[q], 1)
    return np.nanmedian(f[a]) - np.nanmedian(f[b]), p[0], np.std(f[q] - np.polyval(p, t[q])), np.nanpercentile(f, 99) - np.nanmedian(f[q])


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    orig = r.flux
    print('%-22s step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f' % (('none',) + metrics(t, scene(r, xf, yf, []))))
    for sig in [(0.5,), (0.7,), (0.5, 1.0), (0.4, 0.8, 1.5)]:
        r.flux = psf_correct(r, xf, yf, sig)
        f = scene(r, xf, yf, [])
        print('%-22s step %+6.2f, pre slope %+5.2f, rms %5.2f, peak %.0f' % ((str(sig),) + metrics(t, f)), flush=True)
        np.save('data/fqv_variants/psfmatch_%s.npy' % '_'.join(map(str, sig)), np.array([t, f]))
        r.flux = orig
