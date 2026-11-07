"""Pipeline and light-curve figures for the TESSreduce v2 paper, in the layouts of the v1 figures.

Reads the products written by reduce_target.py. Run: python3 pipeline_figs.py [figure ...]
"""
import os
import sys
import numpy as np
import pandas as pd
from paper_style import plt, fig_width, save, colorbar, DATA, CMAP
from astropy.visualization import simple_norm

MJY_ZP = 16.4  # AB magnitude of 1 mJy

# pre-transient MJD windows used to set the zero level
BASELINE = {'sn2020cdj': (58869, 58881), 'sn2020adw': (58841, 58850), 'sn2020yzo': (59143, 59149),
            'grb191016a': (58771.5, 58772.1), 'dn_sdssj1227': (58710, 58711.2), 'sn2020fqv': (58929, 58935.5), 'sn2020ghq': (58928.5, 58931)}


def baseline(t, f, name):
    lo, hi = BASELINE[name]
    return np.nanmedian(f[(t > lo) & (t < hi)])


def load(name):
    return dict(np.load(os.path.join(DATA, f'{name}.npz'), allow_pickle=True))


def to_mjy(d, name):
    t, f, e = d['lc']
    f = f - baseline(t, f, name)
    scale = 10 ** (-0.4 * (float(d['zp']) - MJY_ZP))
    return t, f * scale, e * scale


def bin_lc(t, f, width=0.25):
    edges = np.arange(np.nanmin(t), np.nanmax(t) + width, width)
    idx = np.digitize(t, edges)
    tb, fb, eb = [], [], []
    for i in np.unique(idx):
        s = (idx == i) & np.isfinite(f)
        if s.sum() > 2:
            tb.append(np.mean(t[s]))
            fb.append(np.mean(f[s]))
            eb.append(np.std(f[s]) / np.sqrt(s.sum()))
    return np.array(tb), np.array(fb), np.array(eb)


def ztf(name, d):
    path = os.path.join(DATA, f'{name}_ztf.csv')
    if not os.path.exists(path):
        from tessreduce.ground_tools import ground
        g = ground(ra=float(d['ra']), dec=float(d['dec']))
        try:
            g.get_ztf_data()
        except KeyError:  # ALeRCE returns no object outside the ZTF footprint
            return None
        if g.ztf is None:
            return None
        g.to_flux(flux_type='mjy')
        g.ztf.to_csv(path, index=False)
    return pd.read_csv(path)


def robust_ylim(ax, y, pad=0.15, lo=0.5, hi=99.5):
    a, b = np.nanpercentile(y, [lo, hi])
    ax.set_ylim(a - pad * (b - a), b + pad * (b - a))


def plot_tess_ztf(ax, name, d, xlim=None):
    t, f, e = to_mjy(d, name)
    tb, fb, eb = bin_lc(t, f)
    ax.plot(t, f, '.', color='0.6', ms=1.5, label=r'\textit{TESS}', rasterized=True)
    ax.errorbar(tb, fb, eb, fmt='o', color='k', ms=2.5, elinewidth=0.5, label=r'\textit{TESS} 6\,hr')
    z = ztf(name, d)
    if z is not None:
        for band, c in [('g', 'green'), ('r', 'red')]:
            s = z[z.fid == band]
            if xlim is not None:
                s = s[(s.mjd > xlim[0]) & (s.mjd < xlim[1])]
            det = np.isfinite(s.flux)
            ax.scatter(s.mjd[~det], s.fluxlim[~det], color=c, alpha=0.6, s=15, marker='v', label=f'ZTF ${band}$ limit')
            ax.errorbar(s.mjd[det], s.flux[det], s.flux_e[det], fmt='o', color=c, ms=3, elinewidth=0.8, label=f'ZTF ${band}$')
    robust_ylim(ax, f)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel('Time (MJD)')
    ax.set_ylabel('Flux (mJy)')


def full_reduction():
    name = 'sn2020cdj'
    d = load(name)
    xlim = (np.nanmin(d['mjd']) - 0.5, np.nanmax(d['mjd']) + 6)
    fig, axs = plt.subplots(1, 2, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
    good = d['raw_lc'] != 0
    axs[0].plot(d['mjd'][good], d['raw_lc'][good], 'k.', ms=2, rasterized=True)
    axs[0].set_xlim(*xlim)
    axs[0].set_xlabel('Time (MJD)')
    axs[0].set_ylabel(r'Flux ($e^-\,s^{-1}$)')
    plot_tess_ztf(axs[1], name, d, xlim)
    axs[1].legend(loc='upper left', frameon=False, fontsize=8)
    save(fig, 'full_reduction_example_2020cdj_v2.pdf')


def image_panel(ax, img, title, lo=0, hi=90, stretch='sqrt', label=''):
    im = ax.imshow(img, origin='lower', cmap=CMAP, vmin=np.nanpercentile(img, lo), vmax=np.nanpercentile(img, hi))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Column')
    colorbar(im, ax, label)


def background():
    """Two-pass background for the highest-background frame of SN 2020fqv: raw frame, pass-1 smooth background
    (interpolated over masked sources and straps), strap QE enhancement, pass-2 background of the difference image,
    and the final difference image."""
    d = load('sn2020fqv')
    raw, bkg1, qe, bkg2, diff = d['raw_frame'], d['bkg1_frame'], d['qe'], d['bkg2_frame'], d['diff_frame']
    smooth = bkg1 / qe
    fig, axs = plt.subplots(1, 5, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, wspace=0.02)
    for i, (ax, img, title, lims, lab) in enumerate((
            (axs[0], raw, 'Raw frame', np.nanpercentile(raw, [1, 99]), r'$e^-\,s^{-1}$'),
            (axs[1], smooth, 'Smooth background', np.nanpercentile(smooth, [1, 99]), r'$e^-\,s^{-1}$'),
            (axs[2], qe, 'Strap QE', np.nanpercentile(qe, [0.5, 99.5]), 'QE'),
            (axs[3], bkg2, 'Pass-2 background', np.nanpercentile(bkg2, [1, 99]), r'$e^-\,s^{-1}$'),
            (axs[4], diff, 'Difference image', np.nanpercentile(diff, [1, 99]), r'$e^-\,s^{-1}$'))):
        im = ax.imshow(img, origin='lower', cmap=CMAP, vmin=lims[0], vmax=lims[1])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('Column')
        if i:
            ax.set_yticklabels([])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, location='bottom')
        cb.set_label(lab)
        cb.locator = plt.MaxNLocator(3)
        cb.update_ticks()
    axs[0].set_ylabel('Row')
    print('background figure: frame %d, MJD %.3f, median background %.0f e/s (sector maximum %.0f)' % (
        int(d['i_bkg']), d['mjd'][int(d['i_bkg'])], np.nanmedian(bkg1), np.nanmax(d['bkg_level'])))
    x, y = d['xy']
    print('  background at the target %.0f e/s; difference-frame robust scatter %.2f e/s' % (
        np.nanmedian(bkg1[y - 4:y + 5, x - 4:x + 5]), 1.4826 * np.nanmedian(np.abs(diff - np.nanmedian(diff)))))
    save(fig, 'background_example_fqv_v2.pdf')


def shifts():
    d = load('sn2020cdj')
    t, s = d['mjd'], d['shift']
    good = np.isfinite(s).all(axis=1) & (np.abs(s).sum(axis=1) > 0)
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width))
    ax.plot(t[good], s[good, 0], '.', color='royalblue', ms=2, label='Row shift', rasterized=True)
    ax.plot(t[good], s[good, 1], '.', color='k', ms=2, label='Column shift', rasterized=True)
    robust_ylim(ax, s[good].ravel(), lo=0.2, hi=99.8)
    ax.set_xlabel('Time (MJD)')
    ax.set_ylabel('Shift (pixels)')
    ax.legend(frameon=False, markerscale=3)
    save(fig, 'sn2020cdj_disp_v2.pdf')


def zeropoint():
    d = load('sn2020cdj')
    mag, flux, eflux, x, y, zp, keep = d['star_zp'].T
    keep = keep.astype(bool) & np.isfinite(zp)
    zpf, zpe = float(d['zp']), float(d['zp_e'])
    lo, med, hi = np.percentile(zp[keep], [16, 50, 84])
    fig, axs = plt.subplots(1, 2, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
    axs[0].hist(zp[keep], bins=12, range=(lo - 3 * (med - lo), hi + 3 * (hi - med)), color='royalblue', alpha=0.5)
    for v, ls in [(med, '--'), (lo, ':'), (hi, ':')]:
        axs[0].axvline(v, ls=ls, color='k')
    axs[0].text(0.03, 0.9, rf'$zp={zpf:.3f}\pm{zpe:.3f}$', transform=axs[0].transAxes, fontsize=11)
    axs[0].set_xlabel('Zeropoint (AB mag)')
    axs[0].set_ylabel('Occurrence')
    axs[1].axhspan(zpf - zpe, zpf + zpe, color='royalblue', alpha=0.35, lw=0)
    axs[1].axhline(zpf, color='royalblue', lw=2)
    axs[1].plot(mag[keep], zp[keep], 'ko', ms=2.5, label='Calibration stars')
    # the magnitude-binned robust combination used by the calibration (field_calibration._binned_zeropoint)
    from tessreduce.field_calibration import _binned_zeropoint
    _, _, bins = _binned_zeropoint(mag[keep], zp[keep])
    if bins is not None:
        bz = 2.5 * np.log10(bins['scale'].values)
        be = 1.0857 * bins['mad'].values / bins['scale'].values / np.sqrt(bins['n'].values)
        axs[1].errorbar(bins['mag_center'], bz, be, fmt='s', color='red', ms=5, elinewidth=1.2, capsize=2,
                        label='Binned combination')
    axs[1].legend(frameon=False, loc='lower left')
    axs[1].set_ylim(lo - 4 * (med - lo), hi + 4 * (hi - med))
    axs[1].set_xlabel(r'Gaia \textit{TESS} magnitude (AB mag)')
    axs[1].set_ylabel('Zeropoint (AB mag)')
    save(fig, 'sn2020cdj_zp_v2.pdf')


def diff_diag():
    d = load('sn2020yzo')
    t, f, e = d['lc']
    f = f - baseline(t, f, 'sn2020yzo')
    tb, fb, eb = bin_lc(t, f)
    fig, axs = plt.subplots(1, 2, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
    # drop frames whose uncertainty is an outlier (> median + 5 x robust scatter of the errors)
    ok = np.isfinite(f) & np.isfinite(e)
    med_e = np.median(e[ok])
    ok &= e < med_e + 5 * 1.4826 * np.median(np.abs(e[ok] - med_e))
    print('diff_diag: dropped %d frames with outlying errors' % (np.isfinite(f).sum() - ok.sum()))
    t, f, e = t[ok], f[ok], e[ok]
    tb, fb, eb = bin_lc(t, f)
    axs[0].errorbar(t, f, e, fmt='.', color='0.5', ms=2, elinewidth=0.3, alpha=0.3, label=r'\textit{TESS}', rasterized=True,
                    zorder=1)
    axs[0].plot(tb, fb, 'o', color='royalblue', ms=3.5, label=r'6\,hr bin', zorder=3)
    robust_ylim(axs[0], f)
    axs[0].set_xlabel('Time (MJD)')
    axs[0].set_ylabel(r'Flux ($e^-\,s^{-1}$)')
    axs[0].legend(frameon=False, loc='lower right', markerscale=2)
    img = d['peak_frame']
    vmin, vmax = np.nanpercentile(img, [1, 99])
    im = axs[1].imshow(img, origin='lower', cmap=CMAP, vmin=vmin, vmax=vmax)
    x, y = d['xy']
    axs[1].add_patch(plt.Rectangle((x - 1.5, y - 1.5), 3, 3, fill=False, color='red', lw=1.2))
    axs[1].set_xlabel('Column')
    axs[1].set_ylabel('Row')
    colorbar(im, axs[1], r'$e^-\,s^{-1}$')
    save(fig, 'sn2020yzo_diff_diag_v2.pdf')


def grb():
    name = 'grb191016a'
    d = load(name)
    t, f, e = to_mjy(d, name)
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width))
    sel = (t - 58772 > -0.5) & (t - 58772 < 1)
    ax.errorbar(t[sel] - 58772, f[sel], e[sel], fmt='o', color='k', ms=2.5, elinewidth=0.5)
    ax.set_xlim(-0.5, 1)
    ax.set_xlabel(r'Time (MJD$-$58772)')
    ax.set_ylabel('Flux (mJy)')
    ax.text(0.05, 0.88, 'GRB 191016A', transform=ax.transAxes, fontsize=11)
    save(fig, 'grb191016a_v2.pdf')


def dwarf_nova():
    name = 'dn_sdssj1227'
    d = load(name)
    t, f, e = to_mjy(d, name)
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width))
    ax.plot(t, f, 'k.', ms=2, rasterized=True)
    ax.set_xlim(58710.5, 58730)
    robust_ylim(ax, f[(t > 58710.5) & (t < 58730)], lo=0.1, hi=99.9)
    ax.locator_params(axis='x', nbins=5)
    ax.set_xlabel('Time (MJD)')
    ax.set_ylabel('Flux (mJy)')
    ax.text(0.4, 0.82, 'SDSS J122740.83+513925.0\nSU UMa type DN', transform=ax.transAxes, fontsize=10)
    save(fig, 'DN_v2.pdf')


def supernova_adw():
    name = 'sn2020adw'
    d = load(name)
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width))
    xlim = (np.nanmin(d['mjd']) - 0.5, np.nanmax(d['mjd']) + 15)
    plot_tess_ztf(ax, name, d, xlim)
    ax.text(0.05, 0.82, 'SN 2020adw\nType Ia', transform=ax.transAxes, fontsize=10)
    ax.legend(frameon=False, loc='lower right', fontsize=7)
    save(fig, 'sn2020adw_v2.pdf')


def kernel():
    shifted = load('sn2020fqv')
    kern = load('sn2020fqv_kernel')
    i = int(shifted['i_bkg'])
    panels = [shifted['aligned_frame'] - shifted['bkg1_frame'], shifted['diff_frame'], kern['diff_frame']]
    fig, axs = plt.subplots(1, 3, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
    for ax, img, title in zip(axs, panels, ['Background subtracted', 'Image alignment', 'Kernel matching']):
        im = ax.imshow(img, origin='lower', cmap=CMAP, vmin=-10, vmax=10)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Column')
    axs[0].set_ylabel('Row')
    colorbar(im, axs[2], r'$e^-\,s^{-1}$')
    save(fig, 'kernel_comparison_fqv_v2.pdf')


SN_PANELS = [('sn2020cdj', 'SN 2020cdj'), ('sn2020adw', 'SN 2020adw'), ('sn2020yzo', 'SN 2020yzo'), ('sn2020fqv', 'SN 2020fqv')]


def isis_lc(name):
    path = os.path.join(DATA, 'tesstransients', f'lc_{name[2:]}_cleaned')
    with open(path) as f:
        ref = float(f.readline().split(':')[1])
    d = np.genfromtxt(path, skip_header=1, names=True)
    return d['BTJD'] + 56999.5, d['cts_per_s'] - ref


def pre_zero(t, f, lo, hi):
    return f - np.nanmedian(f[(t > lo) & (t < hi)])


def pipeline_comparison():
    """Differential light curves in e-/s at native cadence from TESSreduce v1, ISIS and the current TESSreduce,
    zeroed on the same pre-explosion window."""
    fig, axs = plt.subplots(2, 2, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    for ax, (name, label) in zip(axs.flat, SN_PANELS):
        t2, f2 = np.load(os.path.join(DATA, 'compare_v2', f'{name}.npz'))['lc'][:2]
        lo, hi = BASELINE[name]
        ti, fi = isis_lc(name)
        sel = (ti > np.nanmin(t2) - 1) & (ti < np.nanmax(t2) + 1)
        series = [(ti[sel], pre_zero(ti[sel], fi[sel], lo, hi), 'red', 'ISIS (TESS transients)')]
        v1 = os.path.join(DATA, 'v1', f'{name}.npz')
        if os.path.exists(v1):
            tv, fv = np.load(v1)['lc'][:2]
            series.append((tv, pre_zero(tv, fv, lo, hi), 'royalblue', r'\textsc{TESSreduce} v1'))
        series.append((t2, pre_zero(t2, f2, lo, hi), 'k', r'\textsc{TESSreduce} v2'))
        for t, f, c, lab in series:
            ax.plot(t, f, '.', color=c, ms=1.5, label=lab, rasterized=True)
            q = (t > lo) & (t < hi) & np.isfinite(f)
            print('%-10s %-28s pre-SN rms %6.2f e/s, slope %+6.2f e/s/day' % (name, lab, np.std(f[q]), np.polyfit(t[q], f[q], 1)[0]))
        robust_ylim(ax, np.concatenate([s_[1] for s_ in series]), lo=0.5, hi=99.5)
        ax.set_xlim(np.nanmin(t2) - 0.5, np.nanmax(t2) + 0.5)
        ax.text(0.04, 0.92, label, transform=ax.transAxes, va='top')
    for ax in axs[1]:
        ax.set_xlabel('Time (MJD)')
    for ax in axs[:, 0]:
        ax.set_ylabel(r'Flux ($e^-\,s^{-1}$)')
    axs[0, 0].legend(frameon=False, loc='center left', markerscale=4)
    save(fig, 'pipeline_comparison_v2.pdf')

def fqv_comparison():
    """SN 2020fqv at native cadence in e-/s: TESSreduce v1 (first-paper code), ISIS and the current TESSreduce,
    zeroed on the same pre-explosion window."""
    name = 'sn2020fqv'
    lo, hi = BASELINE[name]
    tn, fn = np.load(os.path.join(DATA, 'compare_v2', f'{name}.npz'))['lc'][:2]
    tv, fv = np.load(os.path.join(DATA, 'v1', f'{name}.npz'))['lc'][:2]
    ti, fi = isis_lc(name)
    series = [(ti, pre_zero(ti, fi, lo, hi), 'red', 'ISIS (TESS transients)'),
              (tv, pre_zero(tv, fv, lo, hi), 'royalblue', r'\textsc{TESSreduce} v1'),
              (tn, pre_zero(tn, fn, lo, hi), 'k', r'\textsc{TESSreduce} v2')]
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width), constrained_layout=True)
    for t, f, c, lab in series:
        ax.plot(t, f, '.', color=c, ms=2, label=lab, rasterized=True)
        q = (t > lo) & (t < hi) & np.isfinite(f)
        print('%-28s pre-SN rms %.2f e/s, slope %+.2f e/s/day' % (lab, np.std(f[q]), np.polyfit(t[q], f[q], 1)[0]))
    ax.set_xlim(np.nanmin(tn) - 0.5, np.nanmax(tn) + 0.5)
    robust_ylim(ax, np.concatenate([s_[1] for s_ in series]), lo=0.5, hi=99.5)
    ax.set_xlabel('Time (MJD)')
    ax.set_ylabel(r'Flux ($e^-\,s^{-1}$)')
    ax.legend(frameon=False, loc='upper left', fontsize=8, markerscale=3)
    save(fig, 'sn2020fqv_comparison_v2.pdf')

def ghq_comparison():
    """SN 2020ghq at native cadence in e-/s: ISIS, TESSreduce with the pre-session configuration ('hard' mask, no
    shift refinement, no neighbours) and the current TESSreduce, zeroed on the same early window."""
    name = 'sn2020ghq'
    lo, hi = BASELINE[name]
    d = np.load(os.path.join(DATA, 'compare_v2', f'{name}.npz'))
    tn, fn = d['lc'][:2]
    tp, fp = d['lc_pre'][:2]
    ti, fi = isis_lc(name)
    series = [(ti, pre_zero(ti, fi, lo, hi), 'red', 'ISIS (TESS transients)'),
              (tp, pre_zero(tp, fp, lo, hi), 'royalblue', r'\textsc{TESSreduce} v2 (before fixes)'),
              (tn, pre_zero(tn, fn, lo, hi), 'k', r'\textsc{TESSreduce} v2')]
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width), constrained_layout=True)
    for t, f, c, lab in series:
        ax.plot(t, f, '.', color=c, ms=2, label=lab, rasterized=True)
    ax.set_xlim(np.nanmin(tn) - 0.5, np.nanmax(tn) + 0.5)
    robust_ylim(ax, np.concatenate([s_[1][np.isfinite(s_[1])] for s_ in series[1:]]), lo=0.5, hi=99.5)
    ax.set_xlabel('Time (MJD)')
    ax.set_ylabel(r'Flux ($e^-\,s^{-1}$)')
    ax.legend(frameon=False, loc='upper left', fontsize=8, markerscale=3)
    save(fig, 'sn2020ghq_comparison_v2.pdf')

def slr_panel(name, system):
    from tessreduce.catalog_tools import Get_Catalogue
    from tessreduce.calibration_tools import Tonry_reduce, Make_colours
    import tessreduce.calibration_tools as ct
    d = load(name)
    path = os.path.join(DATA, f'{name}_{system}_cat.csv')
    if not os.path.exists(path):
        from astroquery.vizier import Vizier
        Vizier.TIMEOUT = 600  # 90x90 pixel PS1 cone returns ~26k rows and exceeds the default timeout
        Get_Catalogue(float(d['ra']), float(d['dec']), (1, 90, 90), Catalog=system).to_csv(path, index=False)
    cat = pd.read_csv(path)
    ebv, dat = Tonry_reduce(cat, plot=False, system=system)
    dat = dat.loc[dat['locus'] > 0]
    tonry = np.loadtxt(os.path.join(os.path.dirname(ct.__file__), 'Tonry_splines.txt' if system == 'ps1' else 'SMspline.txt'))
    compare = np.array([['r-i', 'g-r']])
    raw = Make_colours(dat, tonry, compare, Extinction=0, Tonry=True, system=system)
    cor = Make_colours(dat, tonry, compare, Extinction=ebv, Tonry=True, system=system)
    fig, ax = plt.subplots(figsize=(1.5 * fig_width, 1 * fig_width))
    ax.plot(raw['obs r-i'][0], raw['obs g-r'][0], '+', color='orange', alpha=0.5, ms=3, label='Raw', rasterized=True)
    ax.plot(cor['obs r-i'][0], cor['obs g-r'][0], 'o', color='royalblue', alpha=0.5, ms=2, label='Corrected', rasterized=True)
    ax.plot(cor['mod r-i'], cor['mod g-r'], 'k-', label='Model')
    ax.set_xlabel(r'$r-i$')
    ax.set_ylabel(r'$g-r$')
    ax.text(0.6, 0.25, rf'$E(B-V)={float(np.atleast_1d(ebv)[0]):.3f}$', transform=ax.transAxes)
    ax.text(0.6, 0.15, 'PS1' if system == 'ps1' else 'SkyMapper', transform=ax.transAxes)
    ax.legend(frameon=False, loc='upper left', markerscale=2)
    save(fig, f'{name}_SLR_v2.pdf')
    return float(np.atleast_1d(ebv)[0])


def slr():
    print('E(B-V):', slr_panel('sn2020cdj', 'ps1'), slr_panel('sn2020yzo', 'skymapper'))


FIGS = dict(pipeline_comparison=pipeline_comparison, slr=slr, full_reduction=full_reduction, background=background, shifts=shifts, zeropoint=zeropoint,
            diff_diag=diff_diag, grb=grb, dwarf_nova=dwarf_nova, supernova_adw=supernova_adw, kernel=kernel,
            fqv_comparison=fqv_comparison, ghq_comparison=ghq_comparison)

if __name__ == '__main__':
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
