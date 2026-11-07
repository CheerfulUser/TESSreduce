"""Synthetic test of tessreduce.delta_function_fitting.match_kernels: a star field plus a host galaxy at the centre,
frames made with a broader / shifted PSF and a throughput change, an SN of known flux injected on the host.
Checks that the matched difference recovers the SN flux and leaves no residual at the host or the stars."""
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift
from tessreduce.delta_function_fitting import match_kernels

rng = np.random.default_rng(1)
n, N = 90, 40
truth = np.zeros((n, n))
ys, xs = rng.integers(5, n - 5, (2, 150))
truth[ys, xs] = 10 ** rng.uniform(2, 4, 150)
truth[45, 45] += 800  # host under the SN
ref = gaussian_filter(truth, 1.0) + 20
sn = np.linspace(0, 300, N)
frames = []
sn_ap = []  # SN-only flux in the aperture, i.e. what a perfect subtraction would give
for i in range(N):
    sig = 1.0 if i < N // 2 else 1.25  # PSF broadens in "orbit 2"
    off = (0, 0) if i < N // 2 else (0.15, -0.1)
    t = truth.copy()
    t[45, 45] += sn[i]
    im = nd_shift(gaussian_filter(t, sig), off) * (1.0 if i < N // 2 else 0.98) + 20 + rng.normal(0, 1, (n, n))
    frames.append(im)
    p = np.zeros((n, n))
    p[45, 45] = sn[i]
    sn_ap.append(nd_shift(gaussian_filter(p, sig), off)[44:47, 44:47].sum() * (1.0 if i < N // 2 else 0.98))
frames = np.array(frames)
yy, xx = np.mgrid[:n, :n]
fit = (ref > 40) & (np.hypot(yy - 45, xx - 45) > 4) & (yy > 2) & (yy < n - 3) & (xx > 2) & (xx < n - 3)
ap = (slice(44, 47), slice(44, 47))  # 3x3, as diff_lc
for lab, d in (('plain', frames - ref), ('matched', match_kernels(frames, ref, fit, size=5)[0])):
    f = np.nansum(d[:, ap[0], ap[1]], axis=(1, 2))
    err = f - np.array(sn_ap)
    stars = np.nanstd(d[:, fit], axis=1).mean()
    print('%-8s SN flux error orbit 1 %.1f orbit 2 %.1f (rms vs perfect subtraction, SN peak 300) | star-pixel rms %.2f' % (
        lab, np.sqrt(np.mean(err[:N // 2] ** 2)), np.sqrt(np.mean(err[N // 2:] ** 2)), stars))
