"""SN 2020kyx S25 light curves: TESSreduce plain (package defaults) and with kernel_match=True, both with ZTF (top);
ISIS scaled + offset onto ZTF r, with ZTF (bottom). Prints the ZTF r/g residual scores (scale + offset fit of 8-hour
bins, rms relative to ZTF peak) and the per-orbit TESSreduce-vs-ISIS fits."""
import matplotlib
matplotlib.use('Agg')
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fausnaugh_retest import bin8, OUT

fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})


def mjy(d):
    return d['t_tr'], d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4))


plain = np.load(os.path.join(OUT, 'SN2020kyx.npz'))
kern = np.load(os.path.join(OUT, 'SN2020kyx_kernel.npz'))
tp, fp = mjy(plain)
tk, fk = mjy(kern)
lo, hi = tp.min(), tp.max()
t0 = lo
z = pd.read_csv(os.path.join(OUT, 'SN2020kyx_ztf.csv'))
z = z[np.isfinite(z.flux) & (z.mjd > lo) & (z.mjd < hi)]
ti, fi = plain['t_isis'], plain['f_isis']
m = (ti > lo) & (ti < hi) & np.isfinite(fi)
gap = 58995.5


def score(t, f, band):
    s = z[z.fid == band]
    tb, fb = bin8(t, f)
    x = np.interp(s.mjd.values, tb, fb)
    A = np.column_stack([x, np.ones_like(x)])
    c = np.linalg.lstsq(A, s.flux.values, rcond=None)[0]
    return np.std(s.flux.values - A @ c) / np.nanmax(s.flux.values), c


for lab, t, f in (('ISIS', ti[m], fi[m]), ('TESSreduce plain', tp, fp), ('TESSreduce kernel', tk, fk)):
    print('%-18s ZTF r resid %.3f  g resid %.3f' % (lab, score(t, f, 'r')[0], score(t, f, 'g')[0]))
tbi, fbi = bin8(ti[m], fi[m])
for lab, t, f in (('plain', tp, fp), ('kernel', tk, fk)):
    tb, fb = bin8(t, f)
    near = np.array([np.min(abs(tb - x)) < 1 / 6 for x in tbi])
    x = np.interp(tbi[near], tb, fb)
    for o, s in (('orbit 1', tbi[near] <= gap), ('orbit 2', tbi[near] > gap)):
        c = np.linalg.lstsq(np.column_stack([fbi[near][s], np.ones(s.sum())]), x[s], rcond=None)[0]
        print('%-7s %s: TR = %.5f ISIS %+.3f mJy' % (lab, o, *c))
c = score(ti[m], fi[m], 'r')[1]

fig, axs = plt.subplots(2, 1, figsize=(2 * fw, 1.6 * fw), sharex=True, sharey=True)
axs[0].plot(tp - t0, fp, '.', color='tab:red', ms=1, label='TESSreduce, plain')
axs[0].plot(tk - t0, fk, '.', color='tab:blue', ms=1, label='TESSreduce, kernel matched')
axs[1].plot(ti[m] - t0, c[0] * fi[m] + c[1], '.', color='k', ms=1, label='ISIS (scaled to ZTF $r$)')
for ax in axs:
    for b, lab, col in (('r', 'ZTF $r$', 'tab:orange'), ('g', 'ZTF $g$', 'tab:green')):
        s = z[z.fid == b]
        ax.errorbar(s.mjd - t0, s.flux, s.flux_e, fmt='o', color=col, ms=3, lw=0.8, label=lab)
    ax.set_ylabel('Flux (mJy)')
    ax.legend(fontsize=6, frameon=False, loc='upper left', markerscale=3)
axs[0].set_title('SN 2020kyx, TESS S25', fontsize=8)
axs[1].set_xlabel(f'Time $-$ MJD {t0:.2f} (days)')
out = os.path.join(OUT, 'SN2020kyx_kernel_lc.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
