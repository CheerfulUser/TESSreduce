"""Diagnostic (not a paper figure): SN 2020fqv scene light curve, background level, and late-minus-early residual."""
import os
import numpy as np
from paper_style import plt, fig_width, colorbar, CMAP
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'fqv_variants')
v2 = np.load(os.path.join(os.path.dirname(OUT), 'sn2020fqv.npz'), allow_pickle=True)
t, f, e = np.load(os.path.join(OUT, 'default_scene_lc.npy'))
ta, fa, _ = np.load(os.path.join(OUT, 'default_aperture_lc.npy'))
res = np.load(os.path.join(OUT, 'default_resid.npy'))
fig, axs = plt.subplots(1, 3, figsize=(3.6 * fig_width, 1 * fig_width), constrained_layout=True,
                        gridspec_kw=dict(width_ratios=[2, 2, 1]))
axs[0].plot(t, f, 'k.', ms=1.5, label='scene', rasterized=True)
axs[0].plot(ta, fa, '.', color='royalblue', ms=1.5, label='aperture', rasterized=True)
axs[0].set_xlabel('Time (MJD)'); axs[0].set_ylabel(r'Flux ($e^-\,s^{-1}$)'); axs[0].legend(frameon=False, markerscale=4)
axs[1].plot(v2['mjd'], v2['bkg_level'], 'k.', ms=1.5, rasterized=True)
axs[1].set_xlabel('Time (MJD)'); axs[1].set_ylabel(r'Median background ($e^-\,s^{-1}$)'); axs[1].set_yscale('log')
im = axs[2].imshow(res, origin='lower', cmap=CMAP)
axs[2].set_title('late $-$ early (pre-SN)', fontsize=10); colorbar(im, axs[2], r'$e^-\,s^{-1}$')
p = os.path.join(os.path.dirname(OUT), '..', 'diagnostics', 'fqv_diagnostic.pdf')
fig.savefig(p, bbox_inches='tight'); os.system(f'open {p}')
