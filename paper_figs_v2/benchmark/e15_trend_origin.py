"""E15: where do the slow trends near the orbit gap and the sector end come from, alignment or the background?

Constant sources (T ~ 13, 11.5, 10) are injected into the raw frames, following the measured shifts like real stars,
and added to the catalogue mask so the background model treats them as catalogued. Reduced with identical settings:
  recovered flux vs time with the pipeline background and with the background frozen to the clean run
      -> a trend that disappears with the frozen background is flux escaping into the background model
  the background model under each source (5x5 sum, injected minus clean) vs time
  the per-frame position offset of each source from the scene fit's derivative amplitudes vs the measured shifts
      -> a trend in the offset that follows the shifts is alignment
Three real bright stars are shown the same way. Figure with the orbit gap and sector end marked.

usage: python3 -u e15_trend_origin.py <tpf.fits> <label>
"""
import os
import sys
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import empty_positions, VEC  # noqa: E402
from inject_uncatalogued import make_tess, prf_at, render, reduce_quiet  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402
matplotlib.use('Agg', force=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'text.usetex': False})

FLUXES = (1200.0, 5000.0, 20000.0)
SIZE = 9


def direct_fit(raw_minus_bkg, err, x, y, prf, shift):
    """Per-frame weighted fit on the unresampled frames: PRF placed at (x, y) - shift_t, no interpolation of the data."""
    nfr = len(raw_minus_bkg)
    f = np.full(nfr, np.nan)
    h = SIZE // 2
    cent = (SIZE - 1) / 2
    ny, nx = raw_minus_bkg.shape[1:]
    for tt in range(nfr):
        xt, yt = x - shift[tt, 1], y - shift[tt, 0]
        xi, yi = int(round(xt)), int(round(yt))
        if not (h <= xi < nx - h and h <= yi < ny - h):
            continue
        d = raw_minus_bkg[tt, yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()
        e = err[tt, yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()
        if not (np.all(np.isfinite(d)) and np.all(np.isfinite(e)) and np.all(e > 0)):
            continue
        A, _ = sp.build_design_matrix(prf, cent, (xt - xi, yt - yi), [], SIZE, poly_order=2, include_psf_derivatives=True)
        wv = 1.0 / e
        f[tt] = np.linalg.lstsq(A * wv[:, None], d * wv, rcond=None)[0][0]
    return f


def scene_fit(tess, cube, x, y, prf, err=None):
    """Weighted scene fit (target + derivatives + 2nd-order background) returning flux and position offsets."""
    xi, yi = int(round(x)), int(round(y))
    h = SIZE // 2
    cent = (SIZE - 1) / 2
    A, info = sp.build_design_matrix(prf, cent, (x - xi, y - yi), [], SIZE, poly_order=2, include_psf_derivatives=True)
    D = cube[:, yi - h:yi + h + 1, xi - h:xi + h + 1]
    E = err[:, yi - h:yi + h + 1, xi - h:xi + h + 1] if err is not None else None
    f, e, c = sp.fit_scene_lightcurve(D, A, pixel_err=E)
    i, j = info['derivatives']['target']
    with np.errstate(invalid='ignore', divide='ignore'):
        off = np.column_stack([c[i] / c[0], c[j] / c[0]])
    return f, off


if __name__ == '__main__':
    tpf, label = sys.argv[1:3]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, 'weighted')
    os.makedirs(out, exist_ok=True)
    clean = make_tess(tpf, label, {})
    reduce_quiet(clean)
    t = np.asarray(clean.mjd, float)
    nfr = len(t)
    ny, nx = clean.ref.shape
    shift = np.asarray(clean.shift, float)
    shift[~np.isfinite(shift)] = 0
    gaia = pd.read_csv(clean._catalogue_path)
    pos_all = empty_positions(clean, gaia)
    rng = np.random.default_rng(11)
    chosen = []
    for i in rng.permutation(len(pos_all)):
        if all(np.hypot(pos_all[i][0] - c[0], pos_all[i][1] - c[1]) >= 12 for c in chosen):
            chosen.append(pos_all[i])
        if len(chosen) == 2 * len(FLUXES):
            break
    sources = [dict(x=x, y=y, flux=FLUXES[k % len(FLUXES)]) for k, (x, y) in enumerate(chosen)]
    bkg_clean = np.asarray(clean.bkg, np.float32)
    flux_clean = np.asarray(clean.flux, np.float32)
    err_clean = np.asarray(clean.eflux, np.float32) / np.asarray(clean.qe, np.float32)
    mask_clean = np.asarray(clean.mask).copy()
    bkg_level = np.nanmedian(clean.bkg, axis=(1, 2))
    gx, gy = clean.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
    gmag = gaia['RPmag'].values + 0.3561
    # three real bright isolated stars
    real = []
    for i in np.argsort(gmag):
        if not (np.isfinite(gmag[i]) and gmag[i] < 12 and 8 < gx[i] < nx - 9 and 8 < gy[i] < ny - 9):
            continue
        d = np.hypot(gx - gx[i], gy - gy[i])
        if ((d < 4) & (d > 0) & (gmag < gmag[i] + 2)).any():
            continue
        real.append((float(gx[i]), float(gy[i]), float(gmag[i])))
        if len(real) == 3:
            break
    prf0 = prf_at(clean, nx / 2, ny / 2)
    del clean

    inj = make_tess(tpf, label, {})
    add = np.zeros((nfr, ny, nx))
    mask = mask_clean.copy()
    for s in sources:
        for k in range(nfr):
            add[k] += s['flux'] * render(prf0, s['x'] - shift[k, 1], s['y'] - shift[k, 0], (ny, nx))
        xi, yi = int(round(s['x'])), int(round(s['y']))
        m2 = mask if mask.ndim == 2 else mask[0]
        m2[yi - 2:yi + 3, xi - 2:xi + 3] |= 1          # catalogued-source bit, as the mask builder gives a T~11 star
    inj.flux = inj.flux + add
    inj.flux_raw = inj.flux_raw + add
    inj.reduce(mask=mask)
    bkg_inj = np.asarray(inj.bkg, np.float32)
    flux_inj = np.asarray(inj.flux, np.float32)
    err_inj = np.asarray(inj.eflux, np.float32) / np.asarray(inj.qe, np.float32)
    ref_inj = np.asarray(inj.ref, float)
    frozen = flux_inj + (bkg_inj - bkg_clean)         # injected difference cube with the clean background
    shift_inj = np.asarray(inj.shift, float)
    from scipy.ndimage import shift as nd_shift
    raw_inj = np.asarray(inj.flux_raw, float) / np.asarray(inj.qe, float)
    bkg_back = np.array([nd_shift(np.nan_to_num(bkg_inj[i]), [-shift[i, 0], -shift[i, 1]], mode='nearest', order=3) for i in range(nfr)])
    raw_sub = raw_inj - bkg_back
    series = {}
    dshift = np.hypot(*(np.nan_to_num(shift_inj) - shift).T)

    fig, axes = plt.subplots(6, 1, figsize=(10, 13), sharex=True)
    td = t - t[0]
    gaps = np.flatnonzero(np.diff(t) > 0.5)
    rows = []
    w = max(int(round(0.5 / np.nanmedian(np.diff(t)))) | 1, 3)
    for s, c in zip(sources, plt.cm.cividis(np.linspace(0, 0.9, len(sources)))):
        xi, yi = int(round(s['x'])), int(round(s['y']))
        f_pipe, off = scene_fit(inj, flux_inj + ref_inj[None], s['x'], s['y'], prf0, err_inj)
        f_froz, _ = scene_fit(inj, frozen + ref_inj[None], s['x'], s['y'], prf0, err_inj)
        excess = (bkg_inj - bkg_clean)[:, yi - 2:yi + 3, xi - 2:xi + 3].sum(axis=(1, 2))
        f_dir = direct_fit(raw_sub, err_inj, s['x'], s['y'], prf0, shift)
        f_ep, _ = inj.frame_psf_model().photometry(s['x'], s['y'])
        series[f"inj_{s['flux']:.0f}_{xi}_{yi}"] = np.vstack([f_pipe, f_froz, f_dir, f_ep])
        ok = np.isfinite(f_pipe)
        okd = np.isfinite(f_dir)
        axes[0].plot(td[okd], median_filter(f_dir[okd] / s['flux'], w, mode='nearest'), ':', color=c, lw=1.2)
        sl = median_filter(f_pipe[ok] / s['flux'], w, mode='nearest')
        cdx = np.corrcoef(sl, shift[ok, 1])[0, 1]
        cdy = np.corrcoef(sl, shift[ok, 0])[0, 1]
        axes[0].plot(td[ok], median_filter(f_pipe[ok] / s['flux'], w, mode='nearest'), '-', color=c, lw=1, label=f"{s['flux']:.0f} counts: pipeline")
        axes[0].plot(td[ok], median_filter(f_froz[ok] / s['flux'], w, mode='nearest'), '--', color=c, lw=1)
        axes[1].plot(td, median_filter(np.nan_to_num(excess) / s['flux'], w, mode='nearest'), '-', color=c, lw=1)
        axes[2].plot(td[ok], median_filter(off[ok, 0], w, mode='nearest'), '-', color=c, lw=1)
        axes[2].plot(td[ok], median_filter(off[ok, 1], w, mode='nearest'), ':', color=c, lw=1)
        rows.append(dict(kind='injected', flux=s['flux'], x=s['x'], y=s['y'],
                         pipeline_slow_rms_ppm=1e6 * np.std(median_filter(f_pipe[ok] / s['flux'], w, mode='nearest')),
                         frozen_slow_rms_ppm=1e6 * np.std(median_filter(f_froz[ok] / s['flux'], w, mode='nearest')),
                         bkg_excess_slow_rms_ppm=1e6 * np.std(median_filter(np.nan_to_num(excess) / s['flux'], w, mode='nearest')),
                         offset_rms_px=float(np.nanstd(off[ok], axis=0).max()),
                         direct_slow_rms_ppm=1e6 * np.std(median_filter(f_dir[okd] / s['flux'], w, mode='nearest')),
                         epsf_slow_rms_ppm=1e6 * np.std(median_filter(f_ep[np.isfinite(f_ep)] / s['flux'], w, mode='nearest')),
                         epsf_recovered=float(np.nanmedian(f_ep) / s['flux']),
                         corr_slow_dx=cdx, corr_slow_dy=cdy))
        oke = np.isfinite(f_ep)
        axes[0].plot(td[oke], median_filter(f_ep[oke] / s['flux'], w, mode='nearest'), '-.', color=c, lw=1.2)
    axes[0].set_ylabel('Injected: recovered / true\n(solid pipeline, dashed frozen bkg,\ndotted no resampling, dash-dot ePSF)')
    axes[0].legend(fontsize=6, ncol=3)
    axes[1].set_ylabel('Background model excess\nunder source / flux')
    axes[2].set_ylabel('Fitted offset (px)\nsolid dx, dotted dy')
    for (x, y, m), c in zip(real, ('k', 'tab:red', 'tab:blue')):
        f_r, off_r = scene_fit(inj, flux_inj + ref_inj[None], x, y, prf_at(inj, x, y), err_inj)
        f_rd = direct_fit(raw_sub, err_inj, x, y, prf_at(inj, x, y), shift)
        f_re, _ = inj.frame_psf_model().photometry(x, y)
        series[f'real_{m:.2f}'] = np.vstack([f_r, f_rd, f_re])
        oke = np.isfinite(f_re)
        axes[3].plot(td[oke], median_filter(f_re[oke] / np.nanmedian(f_re[oke]), w, mode='nearest'), '-.', color=c, lw=1.2)
        ok = np.isfinite(f_r)
        okd = np.isfinite(f_rd)
        fn = f_r[ok] / np.nanmedian(f_r[ok])
        axes[3].plot(td[ok], median_filter(fn, w, mode='nearest'), '-', color=c, lw=1, label=f'G_RP {m:.1f}')
        axes[3].plot(td[okd], median_filter(f_rd[okd] / np.nanmedian(f_rd[okd]), w, mode='nearest'), ':', color=c, lw=1.2)
        axes[4].plot(td[ok], median_filter(off_r[ok, 0], w, mode='nearest'), '-', color=c, lw=1)
        axes[4].plot(td[ok], median_filter(off_r[ok, 1], w, mode='nearest'), ':', color=c, lw=1)
        rows.append(dict(kind='real', mag=m, x=x, y=y, slow_rms_ppm=1e6 * np.std(median_filter(fn, w, mode='nearest')),
                         direct_slow_rms_ppm=1e6 * np.std(median_filter(f_rd[okd] / np.nanmedian(f_rd[okd]), w, mode='nearest')),
                         epsf_slow_rms_ppm=1e6 * np.std(median_filter(f_re[oke] / np.nanmedian(f_re[oke]), w, mode='nearest')),
                         offset_rms_px=float(np.nanstd(off_r[ok], axis=0).max())))
    axes[3].set_ylabel('Real stars: slow flux\n(solid aligned, dotted no resampling, dash-dot ePSF)')
    np.savez(os.path.join(out, 'e15_series.npz'), t=t, shift=shift, bkg_level=bkg_level, **series)
    axes[3].legend(fontsize=6)
    axes[4].set_ylabel('Real stars: fitted offset (px)')
    axes[5].plot(td, shift[:, 1], '.', ms=1, color='k', label='measured shift dx')
    axes[5].plot(td, shift[:, 0], '.', ms=1, color='tab:red', label='dy')
    ax2 = axes[5].twinx()
    ax2.plot(td, bkg_level, '-', color='tab:orange', lw=1, label='background (counts/px)')
    v = pd.read_csv(f'{VEC}/TessVectors_S{int(inj.sector):03d}_C{int(inj.camera)}_FFI.csv', comment='#')
    tv = v['MidTime'].values + 56999.5
    jit = np.sqrt(sum(v[f'Quat{k}_StdDev_SigClip'].values ** 2 for k in (1, 2, 3)))
    jj = np.abs(t[:, None] - tv[None, :]).argmin(axis=1)
    ax2.plot(td, jit[jj] / np.nanmedian(jit[jj]) * np.nanmedian(bkg_level), '-', color='tab:cyan', lw=1, label='jitter rms (scaled)')
    ax2.set_yscale('log')
    ax2.set_ylabel('Background (orange), jitter (cyan)')
    ax2.legend(fontsize=6, loc='upper right')
    axes[5].set_ylabel('Shift (px)')
    axes[5].legend(fontsize=6, loc='upper left')
    axes[5].set_xlabel('Days since sector start')
    for ax in axes:
        for g in gaps:
            ax.axvspan(td[g], td[g + 1], color='grey', alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out, 'e15_trend_origin.png')
    fig.savefig(path, dpi=140)
    os.system(f'open {path}')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'e15_summary.csv'), index=False)
    print(df.to_string(index=False))
    print(f'shift difference clean vs injected run: median {np.median(dshift):.4f} px, max {dshift.max():.4f}')
