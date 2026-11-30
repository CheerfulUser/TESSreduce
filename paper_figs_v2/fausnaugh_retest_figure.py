"""Figure: current TESSreduce against the ISIS light curves of Fausnaugh et al. (2023, Table 2) for the supernovae
re-tested in fausnaugh_retest.py. TESSreduce is put on the ISIS count-rate scale with the scale and offset fitted
on common 8-hour bins; native cadence (faint) and 8-hour bins (bold) for both."""
import os
import glob
import numpy as np
from paper_style import plt, fig_width, save
from fausnaugh_retest import bin8, OUT

files = sorted(glob.glob(os.path.join(OUT, 'SN*.npz')))
n = len(files)
ncol = 4 if n > 4 else n
nrow = int(np.ceil(n / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(3 * fig_width, 1 * fig_width * nrow), constrained_layout=True, squeeze=False)
for ax, f in zip(axs.flat, files):
    d = np.load(f)
    name = os.path.basename(f)[:-4]
    ti, fi, t2, f2 = d['t_isis'], d['f_isis'], d['t_tr'], d['f_tr']
    ok = np.isfinite(f2)
    sel = (ti > t2[ok].min()) & (ti < t2[ok].max())
    tbi, fbi = bin8(ti[sel], fi[sel])
    tbt, fbt = bin8(t2[ok], f2[ok])
    A = np.column_stack([np.interp(tbi, tbt, fbt), np.ones_like(tbi)])
    c = np.linalg.lstsq(A, fbi, rcond=None)[0]
    ax.plot(ti[sel], fi[sel], '.', color='red', ms=1, alpha=0.25, rasterized=True)
    ax.plot(t2[ok], c[0] * f2[ok] + c[1], '.', color='0.4', ms=1, alpha=0.25, rasterized=True)
    ax.plot(tbi, fbi, 'o', color='red', ms=2.5, label='ISIS (F23)')
    ax.plot(tbt, c[0] * fbt + c[1], 's', color='k', ms=2.5, label=r'\textsc{TESSreduce}')
    lo, hi = np.nanpercentile(np.r_[fbi, c[0] * fbt + c[1]], [0.5, 99.5])
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.25 * (hi - lo))
    ax.text(0.04, 0.92, f"{name.replace('SN', 'SN~')} (S{int(d['sector'])})", transform=ax.transAxes, va='top')
    ax.set_xlabel('Time (MJD)')
for ax in axs[:, 0]:
    ax.set_ylabel('Count rate (ISIS units)')
for ax in axs.flat[n:]:
    ax.axis('off')
axs.flat[0].legend(frameon=False, loc='center left', markerscale=2)
save(fig, 'fausnaugh_retest_v2.pdf')
