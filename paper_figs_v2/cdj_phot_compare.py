"""Diagnostic: SN 2020cdj aperture vs scene photometry light curves (not a paper figure)."""
import os
import numpy as np
from paper_style import plt, fig_width
from pipeline_figs import bin_lc, ztf, load
from cdj_alignment_test import OUT

d = load('sn2020cdj')
zp = float(d['zp'])
scale = 10 ** (-0.4 * (zp - 16.4))
fig, ax = plt.subplots(figsize=(3 * fig_width, 1.2 * fig_width), constrained_layout=True)
for name, c, off in [('default', 'k', 0.0), ('scene_with_derivs', 'royalblue', -0.15)]:
    t, f, _ = np.load(os.path.join(OUT, f'{name}.npz'), allow_pickle=True)['lc']
    f = (f - np.nanmedian(f[(t > 58869) & (t < 58881)])) * scale + off
    tb, fb, eb = bin_lc(t, f)
    ax.plot(t, f, '.', color=c, alpha=0.15, ms=1.5, rasterized=True)
    ax.errorbar(tb, fb, eb, fmt='o', color=c, ms=2.5, label={'default': 'aperture', 'scene_with_derivs': r'scene ($-0.15$ offset)'}[name])
z = ztf('sn2020cdj', d)
for band, c in [('g', 'green'), ('r', 'red')]:
    s = z[(z.fid == band) & np.isfinite(z.flux)]
    ax.errorbar(s.mjd, s.flux, s.flux_e, fmt='s', color=c, ms=3, label=f'ZTF ${band}$')
ax.set_xlim(58869, 58900)
ax.set_ylim(-0.3, 0.3)
ax.set_xlabel('Time (MJD)')
ax.set_ylabel('Flux (mJy)')
ax.legend(frameon=False, ncol=4)
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'diagnostics', 'cdj_aperture_vs_scene.pdf')
fig.savefig(path, bbox_inches='tight')
os.system(f'open {path}')
