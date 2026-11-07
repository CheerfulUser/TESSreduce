"""SN 2020kyx S25 alignment diagnostic. For bright, isolated field stars the difference image is fitted per 8-hour
bin as diff = -(dx dRef/dx + dy dRef/dy), so a misalignment left after TESSreduce's shift correction appears as a
residual (dx, dy) in pixels. Shown against time with TESSreduce's applied shifts, the spacecraft quaternions
(TESSVectors, camera frame, converted at 21 arcsec per pixel) and the SN light curve."""
import matplotlib
matplotlib.use('Agg')
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
from fausnaugh_retest import OUT, VEC

fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})
d = np.load(os.path.join(OUT, 'SN2020kyx_alignment.npz'))
t, s, diff, ref = d['mjd'], d['shift'], d['diff'], d['ref']
f = d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4))
t0 = t.min()
gap = np.argmax(np.diff(t))
ny, nx = ref.shape
cy, cx = ny // 2, nx // 2

# bright isolated stars: local maxima of the reference, 6+ pixels from the edge and from the SN, no brighter
# neighbour within 4 pixels
r = 3
peaks = (ref == maximum_filter(ref, size=9)) & np.isfinite(ref)
yy, xx = np.where(peaks)
keep = (yy >= 6) & (yy < ny - 6) & (xx >= 6) & (xx < nx - 6) & (np.hypot(yy - cy, xx - cx) > 6)
yy, xx = yy[keep], xx[keep]
order = np.argsort(ref[yy, xx])[::-1][:20]
yy, xx = yy[order], xx[order]
gy, gx = np.gradient(ref)

edges = np.arange(t.min(), t.max() + 1 / 3, 1 / 3)
idx = np.digitize(t, edges)
bins = [k for k in np.unique(idx) if (idx == k).sum() > 3]
tb = np.array([t[idx == k].mean() for k in bins])
res = np.full((len(yy), len(bins), 2), np.nan)
for i, (y, x) in enumerate(zip(yy, xx)):
    sl = (slice(y - r, y + r + 1), slice(x - r, x + r + 1))
    A = -np.column_stack([gx[sl].ravel(), gy[sl].ravel(), -np.ones(gx[sl].size)])
    for j, k in enumerate(bins):
        b = np.nanmean(diff[idx == k][:, sl[0], sl[1]], 0).ravel()
        ok = np.isfinite(b) & np.all(np.isfinite(A), 1)
        res[i, j] = np.linalg.lstsq(A[ok], b[ok], rcond=None)[0][:2]
med = np.nanmedian(res, 0)
o1, o2 = tb <= t[gap], tb > t[gap]
print('stars used', len(yy), 'ref counts range %.0f-%.0f' % (ref[yy, xx].min(), ref[yy, xx].max()))
print('residual star shift (pix) orbit 1 median x %.3f y %.3f | orbit 2 median x %.3f y %.3f' % (
    *np.nanmedian(med[o1], 0), *np.nanmedian(med[o2], 0)))

v = pd.read_csv(os.path.join(VEC, f'TessVectors_S025_C{int(d["camera"])}_FFI.csv'), comment='#')
q = v[['Quat1_Med', 'Quat2_Med', 'Quat3_Med']].values * 206265 / 21

fig, ax = plt.subplots(4, 1, figsize=(2 * fw, 2.4 * fw), sharex=True)
ax[0].plot(t - t0, f, '.', color='k', ms=1)
ax[0].set_ylabel('SN flux (mJy)')
ax[1].plot(t - t0, s[:, 0], '.', color='tab:blue', ms=1, label='$x$')
ax[1].plot(t - t0, s[:, 1], '.', color='tab:red', ms=1, label='$y$')
ax[1].set_ylabel('Applied shift (pix)')
for i in range(len(yy)):
    ax[2].plot(tb - t0, res[i, :, 0], '-', color='tab:blue', lw=0.3, alpha=0.4)
    ax[2].plot(tb - t0, res[i, :, 1], '-', color='tab:red', lw=0.3, alpha=0.4)
ax[2].plot(tb - t0, med[:, 0], 'o', color='tab:blue', ms=2, label='$x$, star median')
ax[2].plot(tb - t0, med[:, 1], 'o', color='tab:red', ms=2, label='$y$, star median')
ax[2].axhline(0, color='0.5', lw=0.5)
ax[2].set_ylabel('Residual shift (pix)')
vt = v.MidTime.values + 56999.5
for k, (lab, col) in enumerate((('Quat 1', 'tab:blue'), ('Quat 2', 'tab:red'), ('Quat 3', 'tab:green'))):
    ax[3].plot(vt - t0, q[:, k], '.', color=col, ms=1, label=lab)
ax[3].set_ylabel('Quaternion (pix)')
ax[3].set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
for a in ax:
    a.axvline(t[int(d['ref_ind'])] - t0, color='0.5', ls='--', lw=0.8)
for a in ax[1:]:
    a.legend(fontsize=6, frameon=False, markerscale=3, ncol=3)
ax[0].set_title('SN 2020kyx, TESS S25 (dashed: reference frame)', fontsize=8)
fig.align_ylabels(ax)
out = os.path.join(OUT, 'SN2020kyx_alignment.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
