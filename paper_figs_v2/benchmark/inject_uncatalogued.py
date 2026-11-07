"""Q5: how much flux of an UNCATALOGUED source does the background model absorb?

Static transients (rise over 5 d, exponential decay, peak 20-1200 counts/s ~ T 17.5-13.1) and asteroid-like
moving sources (constant flux, 0.3 and 0.05 px per 10-min frame ~ 38 and 6 arcsec/h) are injected with the local
PRF into the raw frames at blank positions, following the measured pointing shifts so they behave like real sources.
The cutout is reduced clean and injected with identical settings; per frame and source the absorbed flux is the sum of
(bkg_injected - bkg_clean) over the PRF footprint and the recovered flux is a fixed-position PRF fit on the injected
difference frame minus the same fit on the clean frame (so local false flux cancels).

usage: python3 -u inject_uncatalogued.py <tpf.fits> <label> <variant> [key=value ...]
writes data/benchmark/eval/<label>/<variant>/inject.json and inject.pdf
"""
import io
import json
import os
import sys
import time
import contextlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from neighbour_regression import gaia_csv  # noqa: E402
from eval_reduction import parse_kw, empty_positions, VEC, robust_std  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402
matplotlib.use('Agg', force=True)
plt.rcParams['text.usetex'] = False

PEAKS = (20., 80., 300., 1200.)
RATES = (0.3, 0.05)           # px per frame
MOVING_FLUX = 100.
FOOT = 4                      # half-width of the footprint for the absorbed-flux sum


def make_tess(tpf, label, kw):
    t = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default',
                      vector_path=VEC, reduce=False, **kw)
    t._catalogue_path = gaia_csv(label, float(t.ra), float(t.dec))
    return t


def prf_at(tess, x, y):
    col = int(np.clip(tess.column - int(tess.size // 2) + int(round(x)) + 45, 45, 2090))
    row = int(np.clip(tess.row - int(tess.size // 2) + int(round(y)) + 1, 10, 2040))
    return sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)


def render(prf, x, y, shape):
    p = prf.locate(x, y, shape)
    s = np.nansum(p)
    return p / s if s > 0 else np.zeros(shape)


def transient_lc(t, t_peak, peak):
    f = np.zeros_like(t)
    rise = (t > t_peak - 5) & (t <= t_peak)
    f[rise] = peak * ((t[rise] - (t_peak - 5)) / 5) ** 2
    dec = t > t_peak
    f[dec] = peak * np.exp(-(t[dec] - t_peak) / 10)
    return f


def fixed_fit(cube, prf, x, y, size=9):
    """Fixed-position PRF + linear background amplitude per frame (scene_photom basis, no neighbours)."""
    xi, yi = int(np.round(x)), int(np.round(y))
    half = size // 2
    cent = (size - 1) / 2
    A, _ = sp.build_design_matrix(prf, cent, (x - xi, y - yi), [], size, poly_order=1, include_psf_derivatives=True)
    stamp = cube[:, yi - half:yi + half + 1, xi - half:xi + half + 1]
    flux, _, _ = sp.fit_scene_lightcurve(stamp, A)
    return flux


def reduce_quiet(tess):
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce()


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    kw = parse_kw(sys.argv[4:])
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    os.makedirs(out, exist_ok=True)

    # clean reduction: shifts, blank positions, reference background
    clean = make_tess(tpf, label, kw)
    t0 = time.perf_counter()
    reduce_quiet(clean)
    print(f'clean reduction {time.perf_counter() - t0:.0f}s', flush=True)
    shift = np.asarray(clean.shift, float)        # [dy, dx] per frame, frame -> reference
    shift[~np.isfinite(shift)] = 0
    gaia = pd.read_csv(clean._catalogue_path)
    gx, gy = clean.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
    pos = empty_positions(clean, gaia)
    rng = np.random.default_rng(7)
    # well separated injections (>= 10 px), so none sits in another's PRF wings
    chosen = []
    for i in rng.permutation(len(pos)):
        if all(np.hypot(pos[i][0] - c[0], pos[i][1] - c[1]) >= 10 for c in chosen):
            chosen.append(pos[i])
        if len(chosen) == 3 * len(PEAKS):
            break
    pos = chosen
    mjd = np.asarray(clean.mjd, float)
    ny, nx = clean.ref.shape
    nfr = len(mjd)
    bkg_clean = np.asarray(clean.bkg, np.float32)
    flux_clean = np.asarray(clean.flux, np.float32)
    ref_clean = np.asarray(clean.ref, float)
    gbright = gaia['Gmag'].values < 14    # only stars bright enough to bias a 100-count source nearby
    del clean

    # injection model in raw-frame coordinates: a real source sits at p_ref - shift_t in frame t
    sources = []
    t_peaks = (mjd[0] + 6, mjd[0] + 12, mjd[0] + 18)
    for k, (x, y) in enumerate(pos):
        peak = PEAKS[k % len(PEAKS)]
        sources.append(dict(kind='static', x=x, y=y, peak=peak, t_peak=float(t_peaks[k // len(PEAKS)]),
                            flux=transient_lc(mjd, t_peaks[k // len(PEAKS)], peak)))
    for rate in RATES:
        n = min(nfr, int(round(min(nx, ny) * 0.7 / rate)))
        i0 = (nfr - n) // 2
        xs = np.full(nfr, np.nan)
        ys = np.full(nfr, np.nan)
        xs[i0:i0 + n] = 10 + rate * np.arange(n) * 0.8
        ys[i0:i0 + n] = 10 + rate * np.arange(n) * 0.6
        f = np.where(np.isfinite(xs), MOVING_FLUX, 0.0)
        sources.append(dict(kind='moving', rate=rate, xs=xs, ys=ys, peak=MOVING_FLUX, flux=f))

    inj = make_tess(tpf, label, kw)
    prf0 = prf_at(inj, nx / 2, ny / 2)
    add = np.zeros((nfr, ny, nx))
    for s in sources:
        for t in range(nfr):
            if s['flux'][t] <= 0:
                continue
            if s['kind'] == 'static':
                x, y = s['x'] - shift[t, 1], s['y'] - shift[t, 0]
            else:
                x, y = s['xs'][t] - shift[t, 1], s['ys'][t] - shift[t, 0]
            add[t] += s['flux'][t] * render(prf0, x, y, (ny, nx))
    inj.flux = inj.flux + add
    inj.flux_raw = inj.flux_raw + add
    t0 = time.perf_counter()
    reduce_quiet(inj)
    print(f'injected reduction {time.perf_counter() - t0:.0f}s', flush=True)
    bkg_inj = np.asarray(inj.bkg, np.float32)
    flux_inj = np.asarray(inj.flux, np.float32)
    ref_inj = np.asarray(inj.ref, float)
    dref = (ref_inj - ref_clean)[None]
    dbkg = bkg_inj - bkg_clean
    # the injected difference cube with the clean background instead: any recovery deficit that disappears
    # here was flux absorbed by the background model
    flux_frozen = flux_inj + dbkg
    mask8 = (np.asarray(inj.mask) & 8) > 0
    # per-frame source-hunt mask of the injected run (NaN = excluded from the background)
    hunt = np.asarray(inj._bkgmask)
    hunt = np.isnan(hunt) if hunt.ndim == 3 else None

    rows = []
    series = {}
    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for s in sources:
        absorbed = np.full(nfr, np.nan)
        recovered = np.full(nfr, np.nan)
        in_ref = np.full(nfr, np.nan)
        frozen = np.full(nfr, np.nan)
        near_star = np.zeros(nfr, bool)
        if s['kind'] == 'static':
            xi, yi = int(round(s['x'])), int(round(s['y']))
            absorbed[:] = dbkg[:, yi - FOOT:yi + FOOT + 1, xi - FOOT:xi + FOOT + 1].sum(axis=(1, 2))
            base = fixed_fit(flux_clean, prf0, s['x'], s['y'])
            recovered[:] = fixed_fit(flux_inj, prf0, s['x'], s['y']) - base
            frozen[:] = fixed_fit(flux_frozen, prf0, s['x'], s['y']) - base
            in_ref[:] = fixed_fit(dref, prf0, s['x'], s['y'])[0]
            masked = bool(mask8[yi, xi]) if mask8.ndim == 2 else bool(mask8[:, yi, xi].any())
            hunted = hunt[:, yi, xi] if hunt is not None else np.zeros(nfr, bool)
        else:
            masked = False
            hunted = np.zeros(nfr, bool)
            for t in range(nfr):
                if s['flux'][t] <= 0:
                    continue
                xi, yi = int(round(s['xs'][t])), int(round(s['ys'][t]))
                if not (FOOT < xi < nx - FOOT - 1 and FOOT < yi < ny - FOOT - 1):
                    continue
                absorbed[t] = dbkg[t, yi - FOOT:yi + FOOT + 1, xi - FOOT:xi + FOOT + 1].sum()
                near_star[t] = np.min(np.hypot(gx[gbright] - s['xs'][t], gy[gbright] - s['ys'][t])) < 2.5
                st = slice(t, t + 1)
                base = fixed_fit(flux_clean[st], prf0, s['xs'][t], s['ys'][t])[0]
                recovered[t] = fixed_fit(flux_inj[st], prf0, s['xs'][t], s['ys'][t])[0] - base
                frozen[t] = fixed_fit(flux_frozen[st], prf0, s['xs'][t], s['ys'][t])[0] - base
                in_ref[t] = fixed_fit(dref, prf0, s['xs'][t], s['ys'][t])[0]
                hunted[t] = hunt[t, yi, xi] if hunt is not None else False
        # difference photometry measures flux relative to the reference, which holds part of the source
        expected = s['flux'] - np.nan_to_num(in_ref)
        on = (s['flux'] > 0.5 * s['peak']) & np.isfinite(absorbed) & ~near_star
        sel = on & (np.abs(expected) > 0.25 * s['peak'])
        frac_abs = absorbed[on] / s['flux'][on]
        frac_rec = recovered[sel] / expected[sel]
        frac_frz = frozen[sel] / expected[sel]
        med = lambda a: float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan
        row = dict(kind=s['kind'], peak=float(s['peak']), n_frames=int(on.sum()), masked_bit8=masked,
                   hunted_frac=float(hunted[on].mean()) if on.any() else np.nan,
                   in_reference=med(in_ref / s['peak']),
                   absorbed_median=med(frac_abs), absorbed_counts_median=med(absorbed[on]),
                   absorbed_counts_p95=float(np.nanpercentile(np.abs(absorbed[on]), 95)) if on.any() else np.nan,
                   recovered_median=med(frac_rec), recovered_scatter=float(robust_std(frac_rec)) if sel.any() else np.nan,
                   recovered_clean_bkg=med(frac_frz))
        if s['kind'] == 'static':
            pk = np.argmax(s['flux'])
            row.update(x=float(s['x']), y=float(s['y']), t_peak=s['t_peak'],
                       absorbed_at_peak=float(absorbed[pk] / s['peak']),
                       recovered_at_peak=float(recovered[pk] / expected[pk]) if abs(expected[pk]) > 0 else np.nan)
            axes[0].plot(mjd - mjd[0], absorbed / s['peak'], '.', ms=2, label=f"T {20.8 - 2.5 * np.log10(s['peak']):.1f}")
        else:
            row.update(rate_px_per_frame=float(s['rate']))
            axes[1].plot(mjd - mjd[0], absorbed / s['peak'], '.', ms=2, label=f"{s['rate']} px/frame")
        rows.append(row)
        j = len(rows) - 1
        series[f'absorbed_{j}'] = absorbed
        series[f'recovered_{j}'] = recovered
        series[f'frozen_{j}'] = frozen
        series[f'expected_{j}'] = expected
        series[f'flux_{j}'] = s['flux']
        with np.errstate(invalid='ignore', divide='ignore'):
            fr = np.where(np.abs(expected) > 0.25 * s['peak'], recovered / expected, np.nan)
        axes[2].plot(mjd - mjd[0], fr, '.', ms=2, label=f"{j}: {s['kind']} {s['peak']:.0f}")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    axes[0].set_ylabel('Absorbed fraction (static)')
    axes[1].set_ylabel('Absorbed fraction (moving)')
    axes[2].set_ylabel('Recovered / expected')
    axes[2].set_ylim(-0.2, 1.4)
    axes[2].set_xlabel('Days since sector start')
    for ax in axes:
        ax.axhline(0, color='k', lw=0.5)
        ax.legend(fontsize=6, ncol=5)
    np.savez(os.path.join(out, 'inject_series.npz'), mjd=mjd, **series)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'inject.pdf'))
    with open(os.path.join(out, 'inject.json'), 'w') as f:
        json.dump(dict(label=label, variant=variant, kwargs=kw, sources=rows), f, indent=1)
    os.system(f"open {os.path.join(out, 'inject.pdf')}")
