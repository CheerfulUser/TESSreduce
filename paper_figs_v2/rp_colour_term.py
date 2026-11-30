"""Is TESS_cal - G_RP,cal (AB, Calspec synthetic photometry) a function of colour? Linear and quadratic fits against
PS1 g-r and Gaia BP-RP (both synthetic AB), over the residual-figure sample (-0.5 < g-r < 0.8)."""
import numpy as np
import calibration_figs as cf
from calibrimbore.bill import ps1_bands
import pysynphot as S

GAIA_DIR = cf.GAIA_DIR
bp = S.ArrayBandpass(*np.loadtxt(f'{GAIA_DIR}/gaia3_b.dat')[:, :2].T)
specs = cf.spectra()
tess, rp = cf.syn_mags(specs, cf.tess_band), cf.syn_mags(specs, cf.gaia_bands['r'])
gr = cf.syn_mags(specs, ps1_bands['g']) - cf.syn_mags(specs, ps1_bands['r'])
bprp = cf.syn_mags(specs, bp) - rp
d = (tess - rp) * 1e3
ind = np.isfinite(d) & np.isfinite(gr) & np.isfinite(bprp) & (gr > cf.GR_LIMS[0]) & (gr < cf.GR_LIMS[1])
for name, c in (('g-r (PS1)', gr), ('BP-RP (Gaia)', bprp)):
    x, y = c[ind], d[ind]
    (b0, b1), std1, keep = cf.fit_line(x, y)
    q = np.polyfit(x[keep], y[keep], 2)
    std2 = np.std(y[keep] - np.polyval(q, x[keep]))
    r = np.corrcoef(x[keep], y[keep])[0, 1]
    print('%-13s n=%d  linear: %+.2f %+.2f*colour mmag, rms %.2f (raw rms %.2f), Pearson r %.2f | quadratic rms %.2f | colour range %.2f to %.2f' % (
        name, keep.sum(), b0, b1, std1, np.std(y[keep]), r, std2, x[keep].min(), x[keep].max()), flush=True)

# figure: residual against each colour with the clipped linear fit
from paper_style import plt, fig_width, save
fig, axs = plt.subplots(1, 2, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True, sharey=True)
for ax, (name, c, xlab) in zip(axs, (('g-r', gr, r'$(g-r)_{\rm PS1}$ (AB mag)'), ('BP-RP', bprp, r'$(G_{BP}-G_{RP})$ (AB mag)'))):
    x, y = c[ind], d[ind]
    (b0, b1), std, keep = cf.fit_line(x, y)
    ax.plot(x[keep], y[keep], 'o', color='k', ms=3)
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, b0 + b1 * xx, color='royalblue', lw=2, label=rf'${b0:+.1f}{b1:+.1f}\,x$ (rms {std:.1f})')
    ax.axhline(0, color='0.5', ls='--', lw=1)
    ax.set_xlabel(xlab)
    ax.legend(frameon=False, loc='upper left')
axs[0].set_ylabel(r'$TESS_{\rm cal}-G_{RP,\rm cal}$ (mmag)')
save(fig, 'rp_colour_term_v2.pdf')
