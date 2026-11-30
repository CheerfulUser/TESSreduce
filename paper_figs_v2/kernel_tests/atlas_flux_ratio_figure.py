"""ATLAS o flux vs baseline-removed TESSreduce flux (8-hour bins at the ATLAS epochs, 5-sigma ATLAS detections) for
each Fausnaugh re-test SN, with the 1:1 line; points below it mean TESS reads fainter than ATLAS o."""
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
r = pd.read_csv(os.path.join(OUT, 'atlas_flux_ratio.csv')).dropna(subset=['atlas_over_tess'])
fig, axs = plt.subplots(2, 5, figsize=(3 * fw, 1.4 * fw))
for ax, (_, row) in zip(axs.ravel(), r.iterrows()):
    name = row['name']
    d = np.load(os.path.join(OUT, f'{name}.npz'))
    t, f = d['t_tr'], d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4))
    a = pd.read_csv(os.path.join(OUT, f'{name}_atlas.csv'))
    a = pd.DataFrame(dict(mjd=a.MJD, flux=a.uJy / 1e3, err=a.duJy / 1e3, fid=a.F))
    a = a[(a.fid == 'o') & (a.err < 3 * np.median(a.err[a.fid == 'o']))]
    zp = os.path.join(OUT, f'{name}_ztf.csv')
    z = pd.read_csv(zp) if os.path.exists(zp) else pd.DataFrame(columns=['mjd', 'flux', 'flux_e', 'fid'])
    z = z[np.isfinite(z.flux.astype(float))].rename(columns={'flux_e': 'err'})[['mjd', 'flux', 'err', 'fid']]
    g = pd.concat([a, z])
    g = g[(g.mjd > t.min()) & (g.mjd < t.max())]
    det = g[g.flux > 5 * g.err]
    f = f - np.nanmedian(f[t < det.mjd.min() - 1])
    ok = np.isfinite(f)
    tb, fb = bin8(t[ok], f[ok])
    s = a[(a.mjd > t.min()) & (a.mjd < t.max()) & (a.flux > 5 * a.err)]
    s = s[np.array([np.min(np.abs(tb - x)) < 1 / 6 for x in s.mjd])]
    x = np.interp(s.mjd, tb, fb)
    ax.errorbar(x, s.flux, s.err, fmt='s', color='tab:purple', ms=2, lw=0.6)
    lim = [0, 1.1 * max(s.flux.max(), x.max())]
    ax.plot(lim, lim, '-', color='0.5', lw=0.6, label='1:1')
    ax.plot(lim, np.array(lim) * row.atlas_over_tess, '--', color='k', lw=0.6, label='fit')
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_title(f'{name[2:]}: {row.mag_offset:+.2f} mag', fontsize=8)
    ax.set_xlabel('TESS (mJy)')
    ax.set_ylabel('ATLAS $o$ (mJy)')
for ax in axs.ravel()[len(r):]:
    ax.axis('off')
axs[0, 0].legend(fontsize=6, frameon=False)
fig.tight_layout()
out = os.path.join(OUT, 'atlas_flux_ratio.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
