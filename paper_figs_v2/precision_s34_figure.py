"""Paper figure: 1-h photometric precision against TESS magnitude for every TIC star in four TESSELLATE cuts of
Sector 34 camera 2 CCD 3 (56,741 stars; precision_test/precision_cut.py on ozstar), with the TESS-SPOC and QLP
light curves of the same stars measured identically. Left: TESSreduce density with the binned medians of the three
pipelines. Right: ratio of the TESSreduce precision to TESS-SPOC and to QLP, star by star, median and interquartile
range per magnitude bin. Writes data/precision_s34/summary.json with the numbers quoted in the text."""
import glob
import json
import os
import numpy as np
import pandas as pd
from paper_style import plt, fig_width, save, DATA, CMAP

D = os.path.join(DATA, 'precision_s34')
BINS = np.arange(6, 17.01, 0.5)


def binned(x, y, bins, q=(25, 50, 75), min_n=5):
    out = np.full((len(bins) - 1, len(q)), np.nan)
    for i in range(len(bins) - 1):
        s = (x >= bins[i]) & (x < bins[i + 1]) & np.isfinite(y)
        if s.sum() >= min_n:
            out[i] = np.nanpercentile(y[s], q)
    return 0.5 * (bins[1:] + bins[:-1]), out


df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(D, 'precision_s34_cam2_ccd3_cut*_pub.csv')))])
df = df[np.isfinite(df.precision_ppm)]
spoc = df[np.isfinite(df.tess_spoc_ppm)]
qlp = df[np.isfinite(df.qlp_ppm)]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(3 * fig_width, 1.1 * fig_width))
h = ax.hexbin(df.tmag, df.precision_ppm, yscale='log', gridsize=45, bins='log', cmap=CMAP, mincnt=1, linewidths=0.2)
cb = fig.colorbar(h, ax=ax, pad=0.02)
cb.set_label('Stars per cell')
m, p = binned(df.tmag.values, df.precision_ppm.values, BINS)
ax.plot(m, p[:, 1], '-', color='w', lw=2.5)
ax.plot(m, p[:, 1], '-', color='k', lw=1.2, label=r'\texttt{TESSreduce} (56,741)')
m, p = binned(spoc.tmag.values, spoc.tess_spoc_ppm.values, BINS)
ax.plot(m, p[:, 1], 's-', color='tab:orange', ms=3, lw=1.2, label='TESS-SPOC (%d)' % len(spoc))
m, p = binned(qlp.tmag.values, qlp.qlp_ppm.values, BINS)
ax.plot(m, p[:, 1], 'o-', color='tab:red', ms=3, lw=1.2, label='QLP (%d)' % len(qlp))
ax.set_xlabel(r'\textit{TESS} magnitude')
ax.set_ylabel('1 hr precision (ppm)')
ax.set_xlim(6, 17)
ax.set_ylim(80, 1e5)
ax.legend(loc='upper left')

summary = {}
for name, sub, col, c, mk in (('spoc', spoc, 'tess_spoc_ppm', 'tab:orange', 's'), ('qlp', qlp, 'qlp_ppm', 'tab:red', 'o')):
    r = (sub.precision_ppm / sub[col]).values
    m, p = binned(sub.tmag.values, r, BINS)
    ok = np.isfinite(p[:, 1])
    ax2.fill_between(m[ok], p[ok, 0], p[ok, 2], color=c, alpha=0.25, lw=0)
    ax2.plot(m[ok], p[ok, 1], mk + '-', color=c, ms=3, lw=1.2, label=name.upper().replace('SPOC', 'TESS-SPOC'))
    summary[name] = dict(n=int(len(sub)), bin_centre=m[ok].round(2).tolist(), ratio_median=p[ok, 1].round(3).tolist(),
                         ratio_q25=p[ok, 0].round(3).tolist(), ratio_q75=p[ok, 2].round(3).tolist())
    for lo, hi in ((7, 9), (9, 11), (11, 13), (13, 14)):
        s = (sub.tmag >= lo) & (sub.tmag < hi)
        if s.sum() >= 5:
            summary[name][f'ratio_T{lo}_{hi}'] = dict(n=int(s.sum()), median=float(np.nanmedian(r[s])),
                                                     q25=float(np.nanpercentile(r[s], 25)), q75=float(np.nanpercentile(r[s], 75)))
ax2.axhline(1, color='k', lw=0.8, ls='--')
ax2.set_xlabel(r'\textit{TESS} magnitude')
ax2.set_ylabel(r'Precision ratio, \texttt{TESSreduce} / other')
ax2.set_xlim(6, 15)
ax2.set_ylim(0.3, 3)
ax2.set_yscale('log')
ax2.set_yticks([0.3, 0.5, 1, 2, 3])
ax2.set_yticklabels(['0.3', '0.5', '1', '2', '3'])
ax2.legend(loc='upper right')
fig.tight_layout()
save(fig, 'precision_s34_v2.pdf')

m, p = binned(df.tmag.values, df.precision_ppm.values, BINS)
summary['tessreduce'] = dict(n=int(len(df)), bin_centre=m.round(2).tolist(), median_ppm=np.round(p[:, 1], 1).tolist())
summary['parity_tmag'] = {k: float(np.array(v['bin_centre'])[np.argmin(np.abs(np.array(v['ratio_median']) - 1))])
                          for k, v in summary.items() if k in ('spoc', 'qlp')}
with open(os.path.join(D, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != 'tessreduce'}, indent=1)[:3000])
