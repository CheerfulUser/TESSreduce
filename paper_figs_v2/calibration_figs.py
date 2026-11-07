"""Calibration figures for the TESSreduce v2 paper: filter overlap, composite residuals, extinction coefficients.

Synthetic photometry of the Calspec library through calibrimbore (run from source); the
composite coefficients reproduce those hard-coded in tessreduce/catalog_tools.py.
Layouts follow the v1 paper figures.
"""
import sys
import json
import numpy as np
# pysynphot predates numpy 2; restore the removed aliases it calls
np.alltrue = np.all
np.sometrue = np.any
np.product = np.prod
np.trapz = getattr(np, 'trapz', np.trapezoid)
sys.path.insert(0, '/Users/rridden/Documents/work/code/calibrimbore')

from paper_style import plt, fig_width, save, DATA
import os
from glob import glob
import astropy.table as at
import pysynphot as S
from astropy.stats import sigma_clip
from extinction import fitzpatrick99, apply
from calibrimbore.calibrimbore import sauron
from calibrimbore.bill import ps1_bands, skymapper_bands, synmag, get_pb_zpt

CAL = '/Users/rridden/Documents/work/code/calibrimbore/calibrimbore/data/calspec'
TESS_BAND = '/Users/rridden/Documents/work/code/calibrimbore/examples/tess.dat'
GAIA_DIR = '/Users/rridden/Documents/work/code/calibrimbore/calibrimbore/data/gaia_bands'
GR_LIMS = [-0.5, 0.8]
EBV = 0.01
RV = 3.1
BAND_COLOURS = {'g': 'green', 'r': 'red', 'i': 'k', 'z': 'm', 'y': 'sienna'}
SYSTEM_LABEL = {'ps1': 'PS1', 'skymapper': 'SkyMapper'}

gaia_bands = {k: S.ArrayBandpass(*np.loadtxt(f'{GAIA_DIR}/gaia3_{k}.dat')[:, :2].T) for k in 'bgr'}
t = np.loadtxt(TESS_BAND)
tess_band = S.ArrayBandpass(t[:, 0], t[:, 1], waveunits='Angstrom')


def spectra():
    files = np.sort(glob(CAL + '/*.dat'))
    return [at.Table.read(f, format='ascii') for f in files]


def syn_mags(specs, band, ebv=0.0):
    zp = get_pb_zpt(band, reference='ab', model_mag=0)
    out = []
    for s in specs:
        wave = np.asarray(s['wave'], dtype=float)
        flux = np.asarray(s['flux'], dtype=float)
        if ebv > 0:
            flux = apply(fitzpatrick99(wave, ebv * RV, RV), flux)
        out.append(synmag(S.ArraySpectrum(wave, flux, fluxunits='flam', keepneg=True), band, zp))
    return np.array(out)


def fit_line(x, y):
    keep = np.isfinite(x) & np.isfinite(y)
    for _ in range(10):
        c = np.polyfit(x[keep], y[keep], 1)
        new = keep & ~sigma_clip(y - np.polyval(c, x), 3).mask
        if (new == keep).all():
            break
        keep = new
    std = np.std(y[keep] - np.polyval(c, x[keep]))
    return c[::-1], std, keep  # (intercept, slope)


def filter_panel(name, bands, labels, colours):
    hd = at.Table.read(os.path.join(CAL, 'hd2811_stis_002.dat'), format='ascii')
    w = np.asarray(hd['wave'])
    f = np.asarray(hd['flux'])
    sel = (w > 3700) & (w < 11500)
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width))
    ax.plot(w[sel], f[sel] / np.nanmax(f[sel]), color='steelblue', alpha=0.5, lw=1)
    tw = tess_band.wave
    tt = tess_band.throughput / np.nanmax(tess_band.throughput)
    ax.fill_between(tw, tt, color='0.5', alpha=0.1, lw=0)
    ax.plot(tw, tt, color='0.5', lw=1.2)
    ax.text(8300, 0.4, r'\textit{TESS}', color='0.5', fontsize=20, ha='center')
    for b, lab, c in zip(bands, labels, colours):
        thr = b.throughput / np.nanmax(b.throughput)
        ax.plot(b.wave, thr, '--', color=c, lw=1.2)
        ax.text(b.pivot(), 1.03, lab, color=c, ha='center', fontsize=11)
    ax.set_xlim(3700, 11500)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel(r'Wavelength (\AA)')
    ax.set_ylabel('Normalised flux/throughput')
    save(fig, name)


def filter_figures():
    for system, bands in [('ps1', ps1_bands), ('skymapper', skymapper_bands)]:
        names = 'grizy' if system == 'ps1' else 'griz'
        lab = SYSTEM_LABEL[system]
        filter_panel(f'calspec_spec_example_tess{"" if system == "ps1" else "_SM"}_v2.pdf',
                     [bands[k] for k in names], [f'{lab} ${k}$' for k in names], [BAND_COLOURS[k] for k in names])
    filter_panel('calspec_spec_gaia_tess_v2.pdf', [gaia_bands['g'], gaia_bands['r']],
                 [r'Gaia $G$', r'Gaia $G_{RP}$'], ['green', 'red'])


def filters_three_panel():
    hd = at.Table.read(os.path.join(CAL, 'hd2811_stis_002.dat'), format='ascii')
    w = np.asarray(hd['wave']) / 10
    f = np.asarray(hd['flux'])
    sel = (w > 350) & (w < 1150)
    fig, axs = plt.subplots(1, 3, figsize=(3 * fig_width, 1 * fig_width), sharey=True, constrained_layout=True)
    sets = [('PS1', [(f'${k}$', ps1_bands[k], BAND_COLOURS[k]) for k in 'grizy']),
            ('SkyMapper', [(f'${k}$', skymapper_bands[k], BAND_COLOURS[k]) for k in 'griz']),
            ('Gaia DR3', [('$G_{BP}$', gaia_bands['b'], 'royalblue'), ('$G$', gaia_bands['g'], 'green'),
                          ('$G_{RP}$', gaia_bands['r'], 'red')])]
    tt = tess_band.throughput / np.nanmax(tess_band.throughput)
    for ax, (label, bands) in zip(axs, sets):
        ax.plot(w[sel], f[sel] / np.nanmax(f[sel]), color='steelblue', alpha=0.5, lw=0.8)
        ax.fill_between(tess_band.wave / 10, tt, color='0.5', alpha=0.15, lw=0)
        ax.plot(tess_band.wave / 10, tt, color='0.4', lw=1.5)
        ax.text(830, 0.4, r'\textit{TESS}', color='0.4', fontsize=18, ha='center')
        for lab, b, c in bands:
            thr = b.throughput / np.nanmax(b.throughput)
            ax.plot(b.wave / 10, thr, '--', color=c, lw=1.2)
            ax.text(np.sum(b.wave * thr) / np.sum(thr) / 10, 1.03, lab, color=c, ha='center', fontsize=11)
        ax.set_xlim(350, 1150)
        ax.set_ylim(0, 1.15)
        ax.set_title(label, fontsize=12)
        ax.set_xlabel('Wavelength (nm)')
    axs[0].set_ylabel('Normalised flux/throughput')
    save(fig, 'filters_v2.pdf')


def _residual_panel(ax, diff, xlabel, label):
    keep = ~sigma_clip(diff, sigma=3).mask
    lo, med, hi = np.percentile(diff[keep], [16, 50, 84])
    med = med + 0.0  # avoid printing -0.0
    counts, _, _ = ax.hist(diff[keep], bins=6, color='royalblue', alpha=0.5)
    ax.axvline(med, ls='--', color='k')
    ax.axvline(lo, ls=':', color='k')
    ax.axvline(hi, ls=':', color='k')
    # headroom above the histogram so the labels never overlap it
    ax.set_ylim(0, 1.45 * counts.max())
    ax.text(0.04, 0.92, label, transform=ax.transAxes, va='top')
    ax.text(0.96, 0.92, rf'${abs(med) if abs(med) < 0.05 else med:.1f}^{{+{hi - med:.1f}}}_{{-{med - lo:.1f}}}$',
            transform=ax.transAxes, va='top', ha='right')
    ax.set_xlabel(xlabel)
    return dict(median=med, p16=lo, p84=hi, n=int(keep.sum()), n_clipped=int((~keep).sum()))


def residual_figures(specs):
    """Residuals of the PS1 and SkyMapper composite TESS magnitudes, and of Gaia G_RP (AB) used directly as the
    TESS magnitude, for Calspec spectra with -0.5 < g-r < 0.8, in one figure."""
    results = {}
    fig, axs = plt.subplots(1, 3, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
    for ax, system in zip(axs, ['ps1', 'skymapper']):
        lab = SYSTEM_LABEL[system]
        s = sauron(band=TESS_BAND, system=system, gr_lims=GR_LIMS, cubic_corr=False, calc_R=False)
        gr = s.sys_mags['g'] - s.sys_mags['r']
        ind = (gr > GR_LIMS[0]) & (gr < GR_LIMS[1]) & ((gr < 0.26855) | (gr > 0.2688))
        s.make_composite()
        diff = (s.mags - s.comp)[ind] * 1e3
        results[lab] = _residual_panel(ax, diff, rf'$TESS_{{\rm cal}}-TESS^{{\rm {lab}}}_{{\rm com}}$ (mmag)', lab)
        results[lab]['coeff'] = [float(c) for c in s.coeff]
    # Gaia G_RP (AB) with the packaged G_BP - G_RP colour correction (tessreduce/gaia_rp_tess_colour.csv), as in
    # the default calibration pathway. The correction is fitted to the Castelli-Kurucz models only, so these Calspec
    # spectra are an independent test.
    tess_ab = syn_mags(specs, tess_band)
    rp_ab = syn_mags(specs, gaia_bands['r'])
    bp_ab = syn_mags(specs, gaia_bands['b'])
    gr = syn_mags(specs, ps1_bands['g']) - syn_mags(specs, ps1_bands['r'])
    import pandas as pd
    table = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tessreduce',
                                     'gaia_rp_tess_colour.csv'), comment='#').values
    colour = bp_ab - rp_ab
    corrected = rp_ab + np.interp(colour, table[:, 0], table[:, 1], left=np.nan, right=np.nan) / 1e3
    ind = np.isfinite(tess_ab) & np.isfinite(corrected) & (gr > GR_LIMS[0]) & (gr < GR_LIMS[1])
    results['Gaia RP + colour'] = _residual_panel(axs[2], (tess_ab - corrected)[ind] * 1e3,
                                                  r'$TESS_{\rm cal}-TESS^{\rm Gaia}_{\rm com}$ (mmag)', r'Gaia')
    axs[0].set_ylabel('Occurrence')
    save(fig, 'calibration_residuals_v2.pdf')
    return results


def extinction_figures(specs):
    results = {}
    tess0 = syn_mags(specs, tess_band)
    tess_r = (syn_mags(specs, tess_band, EBV) - tess0) / EBV
    for system, bands, names, fname, shape in [('PS1', ps1_bands, 'grizy', 'R_all_fits_tess_v2.pdf', (2, 3)),
                                               ('SM', skymapper_bands, 'griz', 'R_griz_fits_skymapper_v2.pdf', (2, 2))]:
        m0 = {k: syn_mags(specs, bands[k]) for k in names}
        R = {k: (syn_mags(specs, bands[k], EBV) - m0[k]) / EBV for k in names}
        gr = m0['g'] - m0['r']
        sel = (gr > GR_LIMS[0]) & (gr < GR_LIMS[1])
        label = 'PS1' if system == 'PS1' else 'SkyMapper'
        series = [(k, R[k], f'{label} ${k}$', rf'$R^{{{system}}}_{k}') for k in names]
        if system == 'PS1':
            series.append(('tess', tess_r, r'\textit{TESS}', r'$R_{tess}'))
        fig, axs = plt.subplots(*shape, figsize=(3 * fig_width, 0.6 * shape[0] * fig_width), constrained_layout=True)
        res = {}
        for ax, (k, y, title, rlab) in zip(axs.flat, series):
            coeff, std, keep = fit_line(gr[sel], y[sel])
            xx = np.linspace(gr[sel].min(), gr[sel].max(), 10)
            ax.plot(xx, coeff[0] + coeff[1] * xx, color='royalblue', lw=1.5)
            ax.plot(gr[sel][keep], y[sel][keep], 'ko', ms=2)
            ax.text(0.95, 0.82, title, transform=ax.transAxes, ha='right', fontsize=11)
            ax.text(0.03, 0.05, rf'{rlab}={coeff[0]:.3f}{coeff[1]:+.3f}(g-r)_{{\rm int}}\pm{std:.3f}$',
                    transform=ax.transAxes, fontsize=8)
            res[k] = [float(coeff[0]), float(coeff[1]), float(std)]
        for ax in axs[-1]:
            ax.set_xlabel(r'$(g-r)_{\rm int}$')
        for ax in axs[:, 0]:
            ax.set_ylabel(r'$R$')
        save(fig, fname)
        results[system] = res
    return results


if __name__ == '__main__':
    specs = spectra()
    filter_figures()
    filters_three_panel()
    out = {'composite': residual_figures(specs), 'R': extinction_figures(specs)}
    with open(os.path.join(DATA, 'calibration_numbers.json'), 'w') as f:
        json.dump(out, f, indent=1)
