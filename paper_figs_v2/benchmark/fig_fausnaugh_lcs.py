"""The Fausnaugh supernova set: TESSreduce with the previous pipeline (grey) and the new defaults (black), with the
ISIS light curve brought onto the TESSreduce flux scale by the fitted scale+offset (orange). Points only."""
import os, glob, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
plt.rcParams.update({'font.family': 'serif', 'font.size': 8})
def bin8(t, f):
    e = np.arange(t.min(), t.max() + 1/3, 1/3); i = np.digitize(t, e); k = [j for j in np.unique(i) if np.isfinite(f[i == j]).sum() > 3]
    return np.array([np.nanmean(t[i == j]) for j in k]), np.array([np.nanmean(f[i == j]) for j in k])
files = [p for p in sorted(glob.glob('data/fausnaugh_retest/SN*.npz')) if '_injection' not in p]
fig, axes = plt.subplots(4, 3, figsize=(13, 12)); axes = axes.ravel()
for ax, p in zip(axes, files):
    name = os.path.basename(p)[:-4]; new = np.load(p); prev = np.load(p.replace('fausnaugh_retest/', 'fausnaugh_retest_prev/'))
    if 't_isis' not in new.files: ax.set_title(name + ' (no ISIS)'); continue
    t, f, ti, fi = new['t_tr'], new['f_tr'], new['t_isis'], new['f_isis']; t0 = np.nanmin(t)
    tb, fb = bin8(t, f); tbi, fbi = bin8(ti, fi)
    common = (tb > tbi.min()) & (tb < tbi.max()); fi_c = interp1d(tbi, fbi, bounds_error=False)(tb[common]); g = np.isfinite(fi_c)
    c = np.linalg.lstsq(np.column_stack([fb[common][g], np.ones(g.sum())]), fi_c[g], rcond=None)[0]
    ax.plot(prev['t_tr'] - t0, prev['f_tr'], '.', ms=1.5, color='lightgrey', label='previous')
    ax.plot(t - t0, f, '.', ms=1.5, color='k', label='new defaults')
    if abs(c[0]) > 0.3:
        ax.plot(ti - t0, (fi - c[1]) / c[0], '.', ms=2, color='tab:orange', alpha=0.7, label='ISIS (scaled to TESSreduce)')
    ax.axhline(0, color='k', lw=0.4)
    ax.set_title(f'{name}  S{int(new["sector"])}  (ISIS scale {c[0]:.2f})', fontsize=8); ax.set_xlabel('Days'); ax.set_ylabel('Counts')
axes[0].legend(fontsize=6)
fig.tight_layout(); path = 'data/benchmark/eval/fausnaugh_lcs.png'; fig.savefig(path, dpi=140); print('saved', path); os.system(f'open {path}')
