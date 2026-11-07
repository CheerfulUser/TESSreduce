"""E9: noise against bin timescale, TESSreduce vs TESS-SPOC vs QLP on the same stars.

For every TIC star in the cutout with a published light curve (and all TIC stars for TESSreduce): the light curve is
divided by a 12-h running median, binned by N frames for N from 1 to ~6 h, and the robust scatter of the binned
curve is compared with the white-noise line (point-to-point scatter / sqrt(N)). The excess over that line against
timescale says where each pipeline's light curves stop averaging down, i.e. how stable they are. TESSreduce is
measured raw and with field cotrending.

usage: python3 -u e9_noise_vs_timescale.py <tpf.fits> <label> <variant>
writes data/benchmark/eval/<label>/<variant>/e9_curves.npz, e9_stars.csv, e9.pdf
"""
import io
import os
import sys
import contextlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import robust_std, EDGE, VEC  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
matplotlib.use('Agg', force=True)
plt.rcParams['text.usetex'] = False

TMAG_MAX = 14.0
HOURS = np.array([0, 1 / 6, 1 / 3, 0.5, 1, 2, 3, 6])   # 0 = single frame


def curve(t, f):
    """Robust scatter (ppm) of the detrended light curve binned to each timescale in HOURS, and the white line."""
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    t, f = t[ok], f[ok] / np.nanmedian(f[ok])
    if len(t) < 200:
        return np.full(len(HOURS), np.nan), np.full(len(HOURS), np.nan)
    dt = np.median(np.diff(t))
    r = f / median_filter(f, size=max(int(round(0.5 / dt)) | 1, 3), mode='nearest') - 1
    p2p = robust_std(np.diff(r)) / np.sqrt(2)
    out, white = [], []
    for h in HOURS:
        n = max(int(round(h / 24 / dt)), 1)
        if n == 1:
            out.append(1e6 * robust_std(r))
            white.append(1e6 * p2p)
            continue
        edges = np.arange(t.min(), t.max() + n * dt, n * dt)
        i = np.digitize(t, edges)
        rb = np.array([np.mean(r[i == k]) for k in np.unique(i) if (i == k).sum() >= 0.7 * n])
        out.append(1e6 * robust_std(rb) if len(rb) > 10 else np.nan)
        white.append(1e6 * p2p / np.sqrt(n))
    return np.array(out), np.array(white)


def published(tic, author, sector):
    import lightkurve as lk
    try:
        s = lk.search_lightcurve(f'TIC {tic}', author=author, sector=sector)
        if len(s) == 0:
            return None
        kw = dict(flux_column='pdcsap_flux', quality_bitmask='default') if author == 'TESS-SPOC' else {}
        lc = s[0].download(**kw).remove_nans()
        return np.asarray(lc.time.value, float) + 56999.5, np.asarray(lc.flux.value, float)
    except Exception as err:
        print(f'  {author} TIC {tic}: {str(err).splitlines()[0][:80]}', flush=True)
        return None


def tr_lcs(tess, x, y):
    lc0, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False)
    lc1, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False, cotrend=True)
    return np.asarray(lc0[1], float), np.asarray(lc1[1], float)


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    os.makedirs(out, exist_ok=True)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default',
                         vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    # no stdout redirection here: lightkurve's downloads in worker threads write to whatever sys.stdout was
    tess.reduce()
    t = np.asarray(tess.mjd, float)
    ny, nx = tess.ref.shape
    from astroquery.mast import Catalogs
    cat = Catalogs.query_region(f'{tess.ra} {tess.dec}', radius=0.75 * nx * 21 / 3600, catalog='TIC')
    cat = cat[(cat['Tmag'] < TMAG_MAX) & (cat['objType'] == 'STAR')]
    x, y = tess.wcs.all_world2pix(np.asarray(cat['ra'], float), np.asarray(cat['dec'], float), 0)
    inside = (x > EDGE) & (y > EDGE) & (x < nx - EDGE - 1) & (y < ny - EDGE - 1)
    cat, x, y = cat[inside], x[inside], y[inside]
    print(f'{len(cat)} TIC stars brighter than {TMAG_MAX}', flush=True)
    sector = int(tess.sector)
    tics = [int(c) for c in cat['ID']]
    tm = np.asarray(cat['Tmag'], float)
    lcs = Parallel(n_jobs=8, backend='threading')(delayed(tr_lcs)(tess, float(xi), float(yi)) for xi, yi in zip(x, y))
    # sequential: lightkurve's MAST client is not thread-safe here (a threaded pass died silently)
    pub = {a: [published(tic, a, sector) for tic in tics] for a in ('TESS-SPOC', 'QLP')}
    rows, curves = [], {}
    for k, tic in enumerate(tics):
        c_raw, w_raw = curve(t, lcs[k][0])
        c_ct, w_ct = curve(t, lcs[k][1])
        rec = dict(tic=tic, tmag=tm[k], x=x[k], y=y[k])
        curves[f'tr_{tic}'] = np.vstack([c_raw, w_raw, c_ct, w_ct])
        for a in ('TESS-SPOC', 'QLP'):
            p = pub[a][k]
            if p is not None:
                c, w = curve(*p)
                curves[f'{a}_{tic}'] = np.vstack([c, w])
                rec[f'has_{a}'] = True
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'e9_stars.csv'), index=False)
    np.savez(os.path.join(out, 'e9_curves.npz'), hours=HOURS, **curves)

    # summary: median excess over white (binned scatter / white line) per timescale, bright stars with published LCs
    def excess(keys, row):
        a = np.array([curves[k][row] / curves[k][row + 1] for k in keys])
        return np.nanmedian(a, axis=0)
    print('timescale (h):      ' + '  '.join(f'{h:5.2f}' for h in HOURS))
    for a in ('TESS-SPOC', 'QLP'):
        keys = [f'{a}_{tic}' for tic in tics if f'{a}_{tic}' in curves]
        if keys:
            sel = [int(k.split('_')[1]) for k in keys]
            print(f'{a:10s} n={len(keys):3d} excess/white: ' + '  '.join(f'{v:5.2f}' for v in excess(keys, 0)))
            print(f'  TESSreduce same stars raw:    ' + '  '.join(f'{v:5.2f}' for v in excess([f'tr_{s}' for s in sel], 0)))
            print(f'  TESSreduce same stars cotrend:' + '  '.join(f'{v:5.2f}' for v in excess([f'tr_{s}' for s in sel], 2)))
            print(f'  absolute ppm at 1 h: {a} {np.nanmedian([curves[k][0][4] for k in keys]):.0f}, TESSreduce raw '
                  f'{np.nanmedian([curves[f"tr_{s}"][0][4] for s in sel]):.0f}, cotrend {np.nanmedian([curves[f"tr_{s}"][2][4] for s in sel]):.0f}')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, a in zip(axes, ('TESS-SPOC', 'QLP')):
        keys = [f'{a}_{tic}' for tic in tics if f'{a}_{tic}' in curves]
        if not keys:
            continue
        sel = [int(k.split('_')[1]) for k in keys]
        hh = np.where(HOURS == 0, 0.05, HOURS)
        ax.plot(hh, excess(keys, 0), 's-', color='tab:orange', label=a)
        ax.plot(hh, excess([f'tr_{s}' for s in sel], 0), 'o-', color='k', label='TESSreduce')
        ax.plot(hh, excess([f'tr_{s}' for s in sel], 2), 'o--', color='tab:blue', label='TESSreduce cotrend')
        ax.axhline(1, color='grey', lw=0.8)
        ax.set_xscale('log')
        ax.set_xlabel('Bin timescale (h)')
        ax.set_ylabel('Scatter / white-noise line')
        ax.set_title(f'{len(keys)} stars with {a}')
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'e9.pdf'))
    os.system(f"open {os.path.join(out, 'e9.pdf')}")
