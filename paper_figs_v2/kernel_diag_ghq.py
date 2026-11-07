"""SN 2020ghq: compare per-frame kernels from the package Powell fit and the bright-source linear fit
(sum and second moments vs time)."""
import numpy as np
from sne_bkg_test import setup
from kernel_match_test import linear_kernels

r = setup('sn2020ghq')
t = r.mjd
orig = r.flux.copy()
_, kl, npix, npk = linear_kernels(r, size=7)
r.parallel = True
r.kernel_matching(size=7, diff=True)
kp = np.asarray(r.delta_kernel)
yy, xx = np.indices((7, 7)) - 3
def mom(k):
    s = k.sum((1, 2))
    return s, (k * xx ** 2).sum((1, 2)) / s, (k * yy ** 2).sum((1, 2)) / s
np.savez('data/compare_v2/sn2020ghq_kernels.npz', t=t, kl=kl, kp=kp)
print('bright pixels %d, peaks %d' % (npix, npk))
for lab, k in (('linear', kl), ('powell', kp)):
    s, vx, vy = mom(k)
    for lo, hi, nm in ((58930.5, 58932.5, "before"), (58933.2, 58935.0, "bump"), (58935.8, 58937.5, "after")):
        q = (t > lo) & (t < hi)
        print('%-7s %-6s sum %.4f  var_x %.4f  var_y %.4f  min elem %.4f' % (lab, nm, np.nanmedian(s[q]), np.nanmedian(vx[q]), np.nanmedian(vy[q]), np.nanmin(k[q])))
