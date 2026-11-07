"""E4: is the bright-star precision floor a common-mode systematic?

The 1-h precision of bright stars sits at ~400-500 ppm for every magnitude brighter than T~12 (eval Q1), far above
photon noise, so something systematic limits it. If that systematic is shared by the field's stars (pointing jitter
through PRF mismatch, residual background, focus changes), a basis built from the other stars' light curves removes it
(what SPOC's PDC does with cotrending basis vectors). Here, for each isolated bright star of a reduced cutout:
the 12-h-detrended light curve is regressed on the first n principal components of the other stars' detrended light
curves (leave-one-out, so a star never fits its own noise), and the 1-h precision is recompared. Also reported: the
fraction of each star's variance in the common components and the correlation with the measured shifts.

usage: python3 -u e4_common_mode.py <tpf.fits> <label> <variant>
writes data/benchmark/eval/<label>/<variant>/e4_stars.csv and e4.pdf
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
from eval_reduction import precision, EDGE, VEC  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
matplotlib.use('Agg', force=True)
plt.rcParams['text.usetex'] = False

MAG_MAX = 14.0
N_PC = (1, 2, 4)


def detrend(t, f):
    """Fractional residual after the 12-h running median used by the precision metric (NaN kept)."""
    ok = np.isfinite(f)
    r = np.full_like(f, np.nan)
    dt = np.median(np.diff(t[ok]))
    fn = f[ok] / np.nanmedian(f[ok])
    trend = median_filter(fn, size=max(int(round(0.5 / dt)) | 1, 3), mode='nearest')
    r[ok] = fn / trend - 1
    return r


def one_star(tess, x, y):
    lc, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False)
    return np.asarray(lc[1], float)


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    os.makedirs(out, exist_ok=True)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default',
                         vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce()
    t = np.asarray(tess.mjd, float)
    gaia = pd.read_csv(tess._catalogue_path)
    gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
    gmag = gaia['RPmag'].values + 0.3561
    ny, nx = tess.ref.shape
    stars = []
    for i in np.argsort(gmag):
        if not (np.isfinite(gmag[i]) and gmag[i] < MAG_MAX):
            continue
        if not (EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1):
            continue
        d = np.hypot(gx - gx[i], gy - gy[i])
        if ((d < 3.5) & (d > 0) & (gmag < gmag[i] + 2)).any():
            continue
        stars.append((float(gx[i]), float(gy[i]), float(gmag[i])))
    print(f'{len(stars)} isolated stars brighter than {MAG_MAX}', flush=True)
    F = np.array(Parallel(n_jobs=8, backend='threading')(delayed(one_star)(tess, x, y) for x, y, _ in stars))
    R = np.array([detrend(t, f) for f in F])
    good = np.all(np.isfinite(R), axis=0)
    Rg = R[:, good]
    S = np.asarray(tess.shift, float)[good]

    rows = []
    for k, (x, y, m) in enumerate(stars):
        others = np.delete(np.arange(len(stars)), k)
        # principal components of the other stars' residuals, each star scaled to unit scatter
        X = Rg[others] / np.std(Rg[others], axis=1)[:, None]
        U, s_, Vt = np.linalg.svd(X, full_matrices=False)
        row = dict(x=x, y=y, mag=m, n_other=len(others), flux=float(np.nanmedian(F[k])),
                   precision=precision(t[good], 1 + Rg[k]))
        for n in N_PC:
            B = np.column_stack([Vt[:n].T, np.ones(good.sum())])
            coef = np.linalg.lstsq(B, Rg[k], rcond=None)[0]
            resid = Rg[k] - B @ coef
            row[f'precision_pc{n}'] = precision(t[good], 1 + resid)
            row[f'var_frac_pc{n}'] = 1 - np.var(resid) / np.var(Rg[k])
        # jitter: residual regressed on dx, dy and their squares
        J = np.column_stack([S[:, 1], S[:, 0], S[:, 1] ** 2, S[:, 0] ** 2, S[:, 0] * S[:, 1], np.ones(good.sum())])
        resid = Rg[k] - J @ np.linalg.lstsq(J, Rg[k], rcond=None)[0]
        row['precision_jitter'] = precision(t[good], 1 + resid)
        row['var_frac_jitter'] = 1 - np.var(resid) / np.var(Rg[k])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'e4_stars.csv'), index=False)
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13.5)):
        s = df[(df.mag >= lo) & (df.mag < hi)]
        if len(s):
            print(f'  T {lo}-{hi}: n={len(s)} precision {np.nanmedian(s.precision):.0f} -> pc1 {np.nanmedian(s.precision_pc1):.0f}'
                  f' pc2 {np.nanmedian(s.precision_pc2):.0f} pc4 {np.nanmedian(s.precision_pc4):.0f} ppm;'
                  f' jitter-only {np.nanmedian(s.precision_jitter):.0f} ppm'
                  f' (variance in pc2 {np.nanmedian(s.var_frac_pc2):.2f}, in jitter {np.nanmedian(s.var_frac_jitter):.2f})', flush=True)
    # the leading common component itself
    X = Rg / np.std(Rg, axis=1)[:, None]
    U, s_, Vt = np.linalg.svd(X, full_matrices=False)
    print('singular value fractions:', np.round(s_[:6] ** 2 / np.sum(s_ ** 2), 3), flush=True)
    bkg_level = np.nanmedian(tess.bkg, axis=(1, 2))[good]
    for name, v in (('background level', bkg_level), ('dx', S[:, 1]), ('dy', S[:, 0]), ('|shift|', np.hypot(S[:, 0], S[:, 1]))):
        ok = np.isfinite(v)
        print(f'  corr(PC1, {name}) = {np.corrcoef(Vt[0][ok], v[ok])[0, 1]:+.3f}', flush=True)
    np.savez(os.path.join(out, 'e4_pcs.npz'), t=t[good], pc=Vt[:4], sv=s_, shift=S, bkg_level=bkg_level, R=Rg,
             mags=np.array([m for _, _, m in stars]))
    fig, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(t[good] - t[0], Vt[0], 'k.', ms=1)
    axes[0].set_ylabel('PC 1')
    axes[1].plot(t[good] - t[0], Vt[1], 'k.', ms=1)
    axes[1].set_ylabel('PC 2')
    axes[2].plot(t[good] - t[0], S[:, 1], '.', ms=1, label='dx')
    axes[2].plot(t[good] - t[0], S[:, 0], '.', ms=1, label='dy')
    axes[2].set_ylabel('Shift (px)')
    axes[2].legend()
    axes[3].plot(t[good] - t[0], bkg_level, 'k.', ms=1)
    axes[3].set_ylabel('Background (counts/px)')
    axes[3].set_yscale('log')
    axes[3].set_xlabel('Days since sector start')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'e4.pdf'))
    os.system(f"open {os.path.join(out, 'e4.pdf')}")
