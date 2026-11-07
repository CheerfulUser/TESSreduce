"""Appendix figure: the G_RP -> TESS colour correction, TESS_AB - G_RP,AB against (G_BP - G_RP)_AB. The least-squares cubic
spline is fitted to the Castelli-Kurucz models only (knots from the one-standard-error leave-one-out rule,
data/rp_colour_ck.json) and is the
packaged correction (tessreduce/gaia_rp_tess_colour.csv); the Calspec spectra are an independent test."""
import os
import json
import numpy as np
from scipy.interpolate import LSQUnivariateSpline
from paper_style import plt, fig_width, save

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, 'data', 'gaia_composite.npz'))
t, bp, g, rp = d['mags'].T
src = d['src']
x = bp - rp
y = (t - rp) * 1e3
ck = src == 1
cal = (src == 0) & (x >= x[ck].min()) & (x <= x[ck].max())
o = np.argsort(x[ck])
kn = json.load(open(os.path.join(HERE, 'data', 'rp_colour_ck.json')))['spline_knots']
spl = LSQUnivariateSpline(x[ck][o] + np.arange(ck.sum()) * 1e-9, y[ck][o], kn, k=3)
res = y - spl(x)
rc = res[cal]
print('Calspec independent test: n=%d, mean %+.2f +- %.2f mmag, std %.2f' % (cal.sum(), rc.mean(), rc.std() / np.sqrt(len(rc)), rc.std()))

fig, axs = plt.subplots(2, 1, figsize=(1.5 * fig_width, 1.3 * fig_width), sharex=True,
                        gridspec_kw=dict(height_ratios=[3, 1]), constrained_layout=True)
xx = np.linspace(x[ck].min(), x[ck].max(), 300)
axs[0].plot(x[ck], y[ck], 'o', color='royalblue', ms=3, label='Castelli--Kurucz (fitted)')
axs[0].plot(x[cal], y[cal], 's', mfc='none', color='k', ms=3, label='Calspec (test)')
axs[0].plot(xx, spl(xx), color='red', lw=1.5, label='Smoothing spline')
axs[1].plot(x[ck], res[ck], 'o', color='royalblue', ms=3)
axs[1].plot(x[cal], res[cal], 's', mfc='none', color='k', ms=3)
axs[0].axhline(0, color='0.5', ls='--', lw=1)
axs[1].axhline(0, color='red', lw=1.5)
axs[0].set_ylabel(r'$TESS-G_{RP}$ (mmag)')
axs[1].set_ylabel('Residual (mmag)')
axs[1].set_xlabel(r'$G_{BP}-G_{RP}$ (AB mag)')
axs[0].legend(frameon=False, loc='lower left')
save(fig, 'rp_colour_curve_v2.pdf')
