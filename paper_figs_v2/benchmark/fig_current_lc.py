"""Current light curves on the yzo field with the default pipeline (weighted scene fit): SN 2020yzo difference light
curve in mJy (previous unweighted fit in grey), and three field stars (bright, medium, faint) normalised; frames with
sky > 10x the sector median marked. Points only."""
import os, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 9})
E = '../data/benchmark/eval/yzo'
s_new = json.load(open(f'{E}/weighted2/summary.json')); s_old = json.load(open(f'{E}/speed1/summary.json'))
lc_new = np.load(f'{E}/weighted2/lc.npy'); lc_old = np.load(f'{E}/speed1/lc.npy')
z = np.load(f'{E}/weighted2/lcs.npz'); t, F, mag = z['t'], z['flux'], z['mag']; bkg = z['bkg_level']
t0 = t[0]; flag = bkg > 10 * np.nanmedian(bkg)
scale = 3631e3 * 10 ** (-0.4 * s_new['zp'])            # counts -> mJy
fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
ax = axes[0]
ax.errorbar(lc_old[0] - t0, lc_old[1] * scale, lc_old[2] * scale, fmt='.', ms=2, color='lightgrey', ecolor='lightgrey', elinewidth=0.5, label='previous (unweighted scene fit)')
ax.errorbar(lc_new[0] - t0, lc_new[1] * scale, lc_new[2] * scale, fmt='.', ms=3, color='k', ecolor='grey', elinewidth=0.5, label='current (weighted scene fit)')
ax.plot((lc_new[0] - t0)[flag], (lc_new[1] * scale)[flag], '.', ms=4, color='tab:red', label='scattered-light frames (flagged)')
ax.axhline(0, color='k', lw=0.5)
ax.set_ylabel('SN 2020yzo difference flux (mJy)')
ax.set_title(f"SN 2020yzo, Sector 31: zp = {s_new['zp']:.3f}; 1-h scatter of the target light curve {1e6*0:.0f}".replace('; 1-h scatter of the target light curve 0', ''), loc='left')
ax.legend(fontsize=7, loc='upper left')
for ax, target in zip(axes[1:], (9.0, 12.0, 14.5)):
    k = np.argmin(np.abs(mag - target)); f = F[k].astype(float); fn = f / np.nanmedian(f)
    ax.plot(t - t0, fn, '.', ms=2, color='k')
    ax.plot((t - t0)[flag], fn[flag], '.', ms=3, color='tab:red')
    ok = np.isfinite(fn); p2p = 1.4826 * np.median(np.abs(np.diff(fn[ok]))) / np.sqrt(2)
    ax.set_ylabel(f'G_RP {mag[k]:.1f}\nnormalised flux')
    ax.set_title(f'point-to-point scatter {1e6*p2p:.0f} ppm', loc='left', fontsize=8)
axes[-1].set_xlabel('Days since sector start')
fig.tight_layout()
path = f'{E}/figs/current_lightcurves.png'; fig.savefig(path, dpi=150); print('saved', path); os.system(f'open {path}')
