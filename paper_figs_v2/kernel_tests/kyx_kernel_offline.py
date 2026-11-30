"""Apply match_kernels to the saved SN 2020kyx S25 difference cube (reference added back), fitting on bright
reference pixels away from the SN, and compare the SN 3x3 aperture flux and field-star residuals per orbit."""
import time
import numpy as np
from tessreduce.delta_function_fitting import match_kernels

d = np.load('data/fausnaugh_retest/SN2020kyx_alignment.npz')
t, diff, ref = d['mjd'], d['diff'].astype(float), d['ref']
ny, nx = ref.shape
cy, cx = ny // 2, nx // 2
yy, xx = np.mgrid[:ny, :nx]
fit = (ref > np.nanpercentile(ref, 90)) & (np.hypot(yy - cy, xx - cx) > 4) & (yy >= 2) & (yy < ny - 2) & (xx >= 2) & (xx < nx - 2)
t1 = time.time()
md, k, b = match_kernels(diff + ref, ref, fit, size=5)
md = md
print('fit pixels', fit.sum(), 'time %.1f s' % (time.time() - t1), 'kernel sum median %.4f' % np.nanmedian(k.sum((1, 2))))
gap = np.argmax(np.diff(t))
for lab, cube in (('plain', diff), ('matched', md)):
    sn = np.nansum(cube[:, cy - 1:cy + 2, cx - 1:cx + 2], axis=(1, 2))
    w1 = (t <= t[gap]) & (t > t[gap] - 1)
    w2 = (t > t[gap]) & (t < t[gap + 1] + 1)
    st = [np.nanstd(cube[w][:, fit]) for w in (w1, w2)]
    print('%-8s SN 3x3 last day orbit 1 %.1f first day orbit 2 %.1f | star-pixel rms %.2f / %.2f' % (
        lab, np.nanmedian(sn[w1]), np.nanmedian(sn[w2]), *st))
np.savez('data/fausnaugh_retest/SN2020kyx_kernel_offline.npz', mjd=t, sn_plain=np.nansum(diff[:, cy - 1:cy + 2, cx - 1:cx + 2], axis=(1, 2)),
         sn_matched=np.nansum(md[:, cy - 1:cy + 2, cx - 1:cx + 2], axis=(1, 2)), ksum=k.sum((1, 2)))

# per-star metric (as in the alignment diagnostic): median over 20 bright isolated stars of mean |residual| / peak
from scipy.ndimage import maximum_filter
pk = (ref == maximum_filter(ref, size=9)) & np.isfinite(ref)
sy, sx = np.where(pk)
keep = (sy >= 6) & (sy < ny - 6) & (sx >= 6) & (sx < nx - 6) & (np.hypot(sy - cy, sx - cx) > 6)
sy, sx = sy[keep], sx[keep]
o = np.argsort(ref[sy, sx])[::-1][:20]
sy, sx = sy[o], sx[o]
w0 = t < t.min() + 1
w1 = (t <= t[gap]) & (t > t[gap] - 1)
w2 = (t > t[gap]) & (t < t[gap + 1] + 1)
for lab, cube in (('plain', diff), ('matched', md)):
    out = []
    for w in (w0, w1, w2):
        out.append(np.median([np.nanmean(np.abs(np.nanmean(cube[w][:, y - 1:y + 2, x - 1:x + 2], 0))) / ref[y, x]
                              for y, x in zip(sy, sx)]))
    print('%-8s star |res|/peak: orbit 1 first day %.4f, last day %.4f, orbit 2 first day %.4f' % (lab, *out))
