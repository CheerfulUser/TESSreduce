"""SN 2020kyx S25, saved difference cube: plain reference subtraction vs the new kernel matching (5x5 delta basis,
uniform weights). Top: SN 3x3 aperture flux. Bottom: mean difference stamps over the first day of orbit 2 for the
brightest isolated star and for the SN, plain and matched, on a common colour scale per object."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
from tessreduce.delta_function_fitting import match_kernels

fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})
d = np.load('data/fausnaugh_retest/SN2020kyx_alignment.npz')
t, diff, ref = d['mjd'], d['diff'].astype(float), d['ref']
ny, nx = ref.shape
cy, cx = ny // 2, nx // 2
yy, xx = np.mgrid[:ny, :nx]
fit = (ref > np.nanpercentile(ref, 90)) & (np.hypot(yy - cy, xx - cx) > 4) & (yy >= 2) & (yy < ny - 2) & (xx >= 2) & (xx < nx - 2)
md = match_kernels(diff + ref, ref, fit, size=5)[0]
gap = np.argmax(np.diff(t))
w2 = (t > t[gap]) & (t < t[gap + 1] + 1)
pk = (ref == maximum_filter(ref, size=9)) & np.isfinite(ref)
sy, sx = np.where(pk)
keep = (sy >= 8) & (sy < ny - 8) & (sx >= 8) & (sx < nx - 8) & (np.hypot(sy - cy, sx - cx) > 6)
sy, sx = sy[keep], sx[keep]
j = np.argmax(ref[sy, sx])
star = (sy[j], sx[j])
t0 = t.min()

fig = plt.figure(figsize=(2 * fw, 2.2 * fw))
gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 1, 1])
ax = fig.add_subplot(gs[0, :])
for lab, cube, col in (('Plain subtraction', diff, 'tab:red'), ('Kernel matched', md, 'tab:blue')):
    ax.plot(t - t0, np.nansum(cube[:, cy - 1:cy + 2, cx - 1:cx + 2], axis=(1, 2)), '.', color=col, ms=1, label=lab)
ax.axvline(t[gap] - t0, color='0.5', ls='--', lw=0.8)
ax.set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
ax.set_ylabel('SN 3$\\times$3 flux (counts)')
ax.legend(fontsize=6, frameon=False, markerscale=4)
ax.set_title('SN 2020kyx, TESS S25 (dashed: orbit gap)', fontsize=8)
for row, ((y, x), name) in enumerate(((star, 'Brightest star'), ((cy, cx), 'SN'))):
    stamps = [np.nanmean(c[w2][:, y - 6:y + 7, x - 6:x + 7], 0) for c in (diff, md)]
    v = np.nanmax(np.abs(stamps))
    for col, (im, lab) in enumerate(zip(stamps, ('plain', 'matched'))):
        a = fig.add_subplot(gs[row + 1, col])
        p = a.imshow(im, origin='lower', cmap='RdBu_r', vmin=-v, vmax=v)
        a.set_title(f'{name}, orbit 2 day 1, {lab}', fontsize=8)
        a.set_xlabel('Column (pix)')
        a.set_ylabel('Row (pix)')
        fig.colorbar(p, ax=a, label='Counts', fraction=0.046, pad=0.04)
fig.tight_layout()
out = 'data/fausnaugh_retest/SN2020kyx_kernel_offline.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
