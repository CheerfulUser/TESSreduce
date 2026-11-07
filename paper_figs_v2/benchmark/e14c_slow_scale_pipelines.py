"""E14c: the slow field-wide flux scale (days) in our light curves and in SPOC SAP / QLP SAP for the same stars.

Bright stars of the cutout that have cached published light curves (no MAST queries: files read from the lightkurve
cache). Each light curve is divided by its median (no detrending); the per-frame median over stars is the field flux
scale; its 12-h running median is the slow scale. Reported per pipeline: slow rms over the sector, day-by-day table,
and the correlation with the background level. A slow scale that is the same in all pipelines is in the data
(beaming, throughput, pointing); one that is only ours is a reduction systematic.

usage: python3 -u e14c_slow_scale_pipelines.py <tpf.fits> <label> <variant>
"""
import glob
import os
import sys
import numpy as np
import pandas as pd
from astropy.io import fits
from joblib import Parallel, delayed
from scipy.ndimage import median_filter, shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import VEC  # noqa: E402
from e12_pipeline_scaling import aperture  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

CACHE = os.path.expanduser('~/.lightkurve/cache/mastDownload/HLSP')


def cached(sector):
    out = {}
    for f in glob.glob(f'{CACHE}/hlsp_qlp_tess_ffi_s{sector:04d}-*/*.fits'):
        tic = int(os.path.basename(f).split('-')[1].split('_')[0])
        out.setdefault(tic, {})['QLP'] = f
    for f in glob.glob(f'{CACHE}/hlsp_tess-spoc_tess_phot_*-s{sector:04d}*/*.fits'):
        tic = int(os.path.basename(f).split('_')[4].split('-')[0])
        out.setdefault(tic, {})['SPOC'] = f
    return out


def read(f, col):
    d = fits.getdata(f, 1)
    q = np.asarray(d['QUALITY']) == 0
    t = np.asarray(d['TIME'], float)[q] + 56999.5
    y = np.asarray(d[col], float)[q]
    ok = np.isfinite(y) & (y > 0)
    return t[ok], y[ok]


def slow_scale(t_ref, curves, window=0.5):
    """curves: list of (t, f); interpolated onto t_ref after median normalisation; returns scale and slow part."""
    M = np.full((len(curves), len(t_ref)), np.nan)
    for k, (tc, fc) in enumerate(curves):
        fn = fc / np.nanmedian(fc)
        j = np.abs(t_ref[:, None] - tc[None, :]).argmin(axis=1)
        m = np.abs(t_ref - tc[j]) < 0.3 / 1440
        M[k, m] = fn[j][m]
    scale = np.nanmedian(M, axis=0) - 1
    ok = np.isfinite(scale)
    dt = np.nanmedian(np.diff(t_ref))
    w = max(int(round(window / dt)) | 1, 3)
    slow = np.full_like(scale, np.nan)
    slow[ok] = median_filter(scale[ok], size=w, mode='nearest')
    return scale, slow


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    tess.reduce()
    t = np.asarray(tess.mjd, float)
    sector = int(tess.sector)
    files = cached(sector)
    from astroquery.mast import Catalogs
    cat = pd.read_csv(os.path.join(FIGS, 'data', 'precision_s34', 'tic_cache.csv')) if False else None
    # positions of the cached TICs: from the precision JSON (toi519) or a TIC cone query otherwise
    pos = {}
    jpath = os.path.join(FIGS, 'data', 'precision_toi519_s61.json')
    if label == 'toi519' and os.path.exists(jpath):
        import json
        for r in json.load(open(jpath)):
            pos[int(r['tic'])] = (r['x'], r['y'], r['tmag'])
    else:
        ny, nx = tess.ref.shape
        c = Catalogs.query_region(f'{tess.ra} {tess.dec}', radius=0.75 * nx * 21 / 3600, catalog='TIC')
        x, y = tess.wcs.all_world2pix(np.asarray(c['ra'], float), np.asarray(c['dec'], float), 0)
        for tic, xx, yy, tm in zip(c['ID'], x, y, c['Tmag']):
            pos[int(tic)] = (float(xx), float(yy), float(tm))
    ny, nx = tess.ref.shape
    use = [tic for tic in files if tic in pos and pos[tic][2] < 12.5 and 8 < pos[tic][0] < nx - 9 and 8 < pos[tic][1] < ny - 9]
    print(f'{len(use)} cached bright stars (T<12.5): SPOC {sum("SPOC" in files[t_] for t_ in use)}, QLP {sum("QLP" in files[t_] for t_ in use)}', flush=True)
    S = np.asarray(tess.shift, float)
    S[~np.isfinite(S)] = 0
    raw = np.asarray(tess.flux_raw, float) / tess.qe
    bkg_back = np.array([nd_shift(np.nan_to_num(tess.bkg[i]), [-S[i, 0], -S[i, 1]], mode='nearest', order=3) for i in range(len(raw))])
    sub = raw - bkg_back

    def ours(tic):
        x, y, _ = pos[tic]
        f, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False)
        xr, yr = x - S[:, 1], y - S[:, 0]
        ap = np.array([aperture(sub[i:i + 1], xr[i], yr[i], 1)[0] for i in range(len(t))])
        return np.asarray(f[1], float), ap
    res = Parallel(n_jobs=8, backend='threading')(delayed(ours)(tic) for tic in use)
    sets = {'ours scene': [(t, r[0]) for r in res], 'ours 3x3': [(t, r[1]) for r in res],
            'SPOC SAP': [read(files[tic]['SPOC'], 'SAP_FLUX') for tic in use if 'SPOC' in files[tic]],
            'SPOC PDCSAP': [read(files[tic]['SPOC'], 'PDCSAP_FLUX') for tic in use if 'SPOC' in files[tic]],
            'QLP SAP': [read(files[tic]['QLP'], 'SAP_FLUX') for tic in use if 'QLP' in files[tic]]}
    bkg = np.nanmedian(tess.bkg, axis=(1, 2))
    table = {}
    for name, curves in sets.items():
        if len(curves) < 3:
            continue
        scale, slow = slow_scale(t, curves)
        ok = np.isfinite(slow)
        table[name] = slow
        print(f'{name:12s} n={len(curves):2d}: slow field scale rms {1e6 * np.std(slow[ok]):5.0f} ppm, range {1e6 * slow[ok].min():+6.0f}..{1e6 * slow[ok].max():+6.0f}; '
              f'corr with background {np.corrcoef(slow[ok], bkg[ok])[0, 1]:+.2f}', flush=True)
    print('day-by-day slow scale (ppm):')
    names = list(table)
    print('   day    ' + ''.join(f'{n:>13s}' for n in names) + '      bkg')
    for lo in range(0, int(np.ceil(t.max() - t.min())), 2):
        s = (t - t[0] >= lo) & (t - t[0] < lo + 2)
        if s.any():
            print(f'  {lo:2d}-{lo + 2:2d}   ' + ''.join(f'{1e6 * np.nanmedian(table[n][s]):+13.0f}' for n in names) + f'   {np.nanmedian(bkg[s]):7.1f}')
    np.savez(os.path.join(out, 'e14c_slow_scales.npz'), t=t, bkg=bkg, **{k.replace(' ', '_'): v for k, v in table.items()})
    # day-scale stability per star, before and after dividing by the field's slow scale (leave-one-out): the
    # rms of each star's own slow (12-h median) normalised light curve, median over stars
    print('per-star slow rms (ppm), median over stars: raw -> divided by the leave-one-out field slow scale')
    for name, curves in sets.items():
        if len(curves) < 4:
            continue
        M = np.full((len(curves), len(t)), np.nan)
        for k, (tc, fc) in enumerate(curves):
            fn = fc / np.nanmedian(fc)
            j = np.abs(t[:, None] - tc[None, :]).argmin(axis=1)
            m = np.abs(t - tc[j]) < 0.3 / 1440
            M[k, m] = fn[j][m]
        dt = np.nanmedian(np.diff(t))
        wdw = max(int(round(0.5 / dt)) | 1, 3)
        raw_rms, cor_rms = [], []
        for k in range(len(curves)):
            ok = np.isfinite(M[k])
            if ok.sum() < 200:
                continue
            others = np.delete(np.arange(len(curves)), k)
            field = np.nanmedian(M[others], axis=0)
            okf = ok & np.isfinite(field)
            own = median_filter(M[k][okf], size=wdw, mode='nearest')
            cor = median_filter(M[k][okf] / field[okf], size=wdw, mode='nearest')
            raw_rms.append(np.std(own) / np.mean(own))
            cor_rms.append(np.std(cor) / np.mean(cor))
        print(f'  {name:12s} {1e6 * np.median(raw_rms):6.0f} -> {1e6 * np.median(cor_rms):6.0f}')
