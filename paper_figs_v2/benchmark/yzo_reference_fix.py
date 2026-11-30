"""SN 2020yzo with a pre-explosion reference (frames of the first 8 days), alone and with kernel matching or the
per-orbit reference, around the orbit gap and the peak; difference flux in mJy, points only."""
import os, sys, io, contextlib, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import VEC
from neighbour_regression import gaia_csv
import tessreduce as tr
matplotlib.use('Agg', force=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'text.usetex': False})
tpf = sys.argv[1]; out = '../data/benchmark/eval/yzo/figs'
runs = {'pre-explosion reference': dict(ref=True),
        'kernel 5 per frame': dict(ref=True, kernel_match=True),
        'kernel 5 smoothed 13 frames': dict(ref=True, kernel_match=True, kernel_smooth=13),
        'kernel 7 smoothed 13 frames': dict(ref=True, kernel_match=True, kernel_size=7, kernel_smooth=13),
        'kernel 5 smoothed 37 frames': dict(ref=True, kernel_match=True, kernel_smooth=37)}
res = {}
for name, kw in runs.items():
    ref = kw.pop('ref', False)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False, **kw)
    tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec))
    t = np.asarray(tess.mjd, float)
    stop = int(np.searchsorted(t, t[0] + 8)) if ref else None
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce(ref_stop=stop)
    scale = 3631e3 * 10 ** (-0.4 * float(tess.zp))
    lc = np.asarray(tess.lc, float)
    res[name] = (lc[0] - t[0], lc[1] * scale, lc[2] * scale, t[int(tess.ref_ind)] - t[0], float(tess.zp))
    gap = np.flatnonzero(np.diff(t) > 0.5)[0]
    m1 = (lc[0] >= t[gap] - 0.3) & (lc[0] <= t[gap]); m2 = (lc[0] >= t[gap + 1]) & (lc[0] <= t[gap + 1] + 0.3)
    pre = (lc[0] < t[0] + 8)
    b = np.nanmedian(lc[1][(lc[0] - t[0] >= 20.5) & (lc[0] - t[0] < 21.0)]); a = np.nanmedian(lc[1][(lc[0] - t[0] >= 21.0) & (lc[0] - t[0] < 21.5)])
    print(f'{name}: step at day 21.0 {(a - b) * scale:+.3f} mJy', flush=True)
    print(f'{name}: ref frame at day {t[int(tess.ref_ind)] - t[0]:.1f}, zp {tess.zp:.3f}; pre-explosion level {np.nanmedian(lc[1][pre]) * scale:+.3f} mJy (scatter {np.nanstd(lc[1][pre]) * scale:.3f}); '
          f'7 h before gap {np.nanmedian(lc[1][m1]) * scale:+.3f}, 7 h after {np.nanmedian(lc[1][m2]) * scale:+.3f} mJy; peak {np.nanmax(lc[1]) * scale:.3f} mJy', flush=True)
np.savez(f'{out}/yzo_kernel_variants.npz', **{k.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus'): np.vstack([v[0], v[1], v[2]]) for k, v in res.items()})
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for (name, (td, f, e, rday, zp)), c in zip(res.items(), ('k', 'tab:blue', 'tab:orange', 'tab:red', 'tab:cyan')):
    for ax in axes:
        ax.plot(td, f, '.', ms=2.5 if c != 'lightgrey' else 2, color=c, label=f'{name} (ref day {rday:.1f})')
axes[0].axhline(0, color='k', lw=0.5); axes[1].axhline(0, color='k', lw=0.5)
axes[0].set_ylabel('Difference flux (mJy)'); axes[0].legend(fontsize=7, loc='upper left')
axes[1].set_xlim(8, 25); axes[1].set_ylabel('Difference flux (mJy), zoom'); axes[1].set_xlabel('Days since sector start')
fig.tight_layout(); path = f'{out}/yzo_kernel_variants.png'; fig.savefig(path, dpi=150); print('saved', path); os.system(f'open {path}')
