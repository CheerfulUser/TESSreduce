"""E12: how do TESS-SPOC and QLP reach their bright-star precision? Three checks on the same stars of a reduced cutout:

 A  cadences: which cadences each published light curve keeps, against ours; our precision on their cadences only
 B  per-cadence ratio published/TESSreduce for bright stars: its scatter and its correlation with the quaternion
    jitter RMS (a constant ratio = no per-cadence rescaling; a ratio tracking jitter = one side is jitter-sensitive)
 C  our own simple aperture photometry (fixed 3x3 and 5x5 sums on the background-subtracted, unaligned frames,
    minus a local annulus) against the scene fit and the published SAP columns

usage: python3 -u e12_pipeline_scaling.py <tpf.fits> <label>
"""
import os
import sys
import numpy as np
import pandas as pd
import lightkurve as lk
from scipy.ndimage import median_filter, shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import precision, robust_std, EDGE, VEC  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

TMAG_MAX = 11.5


def detrended(t, f):
    ok = np.isfinite(f) & (f > 0)
    r = np.full_like(f, np.nan)
    dt = np.median(np.diff(t[ok]))
    fn = f[ok] / np.nanmedian(f[ok])
    r[ok] = fn / median_filter(fn, size=max(int(round(0.5 / dt)) | 1, 3), mode='nearest') - 1
    return r


def published(tic, author, sector, col):
    try:
        s = lk.search_lightcurve(f'TIC {tic}', author=author, sector=sector)
        if len(s) == 0:
            return None
        lc = s[0].download(flux_column=col, quality_bitmask='default')
        return np.asarray(lc.time.value, float) + 56999.5, np.asarray(lc.flux.value, float)
    except Exception as err:
        print(f'  {author} TIC {tic}: {str(err).splitlines()[0][:80]}', flush=True)
        return None


def aperture(cube, x, y, half, ann_in=4, ann_out=6):
    xi, yi = int(round(x)), int(round(y))
    st = cube[:, yi - ann_out:yi + ann_out + 1, xi - ann_out:xi + ann_out + 1]
    yy, xx = np.mgrid[-ann_out:ann_out + 1, -ann_out:ann_out + 1]
    r = np.hypot(xx, yy)
    core = (np.abs(xx) <= half) & (np.abs(yy) <= half)
    ann = (r >= ann_in) & (r <= ann_out)
    sky = np.nanmedian(np.where(ann, st, np.nan), axis=(1, 2))
    return np.nansum(np.where(core, st, 0), axis=(1, 2)) - sky * core.sum()


if __name__ == '__main__':
    tpf, label = sys.argv[1:3]
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    tess.reduce()
    t = np.asarray(tess.mjd, float)
    sector = int(tess.sector)
    ny, nx = tess.ref.shape
    from astroquery.mast import Catalogs
    cat = Catalogs.query_region(f'{tess.ra} {tess.dec}', radius=0.75 * nx * 21 / 3600, catalog='TIC')
    cat = cat[(cat['Tmag'] < TMAG_MAX) & (cat['objType'] == 'STAR')]
    x, y = tess.wcs.all_world2pix(np.asarray(cat['ra'], float), np.asarray(cat['dec'], float), 0)
    inside = (x > 7) & (y > 7) & (x < nx - 8) & (y < ny - 8)
    cat, x, y = cat[inside], x[inside], y[inside]
    tics = [int(c) for c in cat['ID']]
    tm = np.asarray(cat['Tmag'], float)
    print(f'{len(tics)} TIC stars brighter than {TMAG_MAX}', flush=True)

    # our frames without resampling: raw/qe minus the pass-2 background shifted back
    S = np.asarray(tess.shift, float)
    S[~np.isfinite(S)] = 0
    raw = np.asarray(tess.flux_raw, float) / tess.qe
    bkg_back = np.array([nd_shift(np.nan_to_num(tess.bkg[i]), [-S[i, 0], -S[i, 1]], mode='nearest', order=3) for i in range(len(raw))])
    sub = raw - bkg_back
    v = pd.read_csv(f'{VEC}/TessVectors_S{sector:03d}_C{tess.camera}_FFI.csv', comment='#')
    tv = v['MidTime'].values + 56999.5
    j = np.abs(t[:, None] - tv[None, :]).argmin(axis=1)
    jit = np.sqrt(sum(v[f'Quat{k}_StdDev_SigClip'].values[j] ** 2 for k in (1, 2, 3)))

    rows = []
    for k, tic in enumerate(tics):
        lc, _ = tess.diff_lc(diff=False, x=float(x[k]), y=float(y[k]), plot=False)
        f_scene = np.asarray(lc[1], float)
        xr, yr = x[k] - S[:, 1], y[k] - S[:, 0]           # per-frame raw position; apertures re-centred per frame
        f_ap3 = np.array([aperture(sub[i:i + 1], xr[i], yr[i], 1)[0] for i in range(len(t))])
        f_ap5 = np.array([aperture(sub[i:i + 1], xr[i], yr[i], 2)[0] for i in range(len(t))])
        row = dict(tic=tic, tmag=tm[k], scene=precision(t, f_scene), ap3=precision(t, f_ap3), ap5=precision(t, f_ap5))
        for author, col in (('TESS-SPOC', 'sap_flux'), ('TESS-SPOC', 'pdcsap_flux'), ('QLP', 'sap_flux'), ('QLP', 'kspsap_flux')):
            p = published(tic, author, sector, col)
            key = f'{author}_{col}'
            if p is None:
                continue
            tp, fp = p
            okp = np.isfinite(fp)
            row[key] = precision(tp[okp], fp[okp])
            # A: cadence matching
            jj = np.abs(t[:, None] - tp[None, :]).argmin(axis=1)
            match = np.abs(t - tp[jj]) < 0.3 / 1440
            kept = match & okp[jj]
            row[key + '_n_pub'] = int(okp.sum())
            row[key + '_n_common'] = int(kept.sum())
            row[key + '_ours_on_their_cadences'] = precision(t[kept], f_scene[kept])
            # B: per-cadence ratio on the common cadences (both 12-h detrended, so only fast structure remains)
            if col == 'sap_flux' and kept.sum() > 200:
                r_ours = detrended(t[kept], f_scene[kept])
                r_them = detrended(t[kept], fp[jj][kept])
                r_ap5 = detrended(t[kept], f_ap5[kept])
                good = np.isfinite(r_ours) & np.isfinite(r_them)
                ratio = (1 + r_them[good]) / (1 + r_ours[good])
                row[key + '_ratio_rms_ppm'] = 1e6 * robust_std(ratio)
                row[key + '_corr_them_jitter'] = float(np.corrcoef(r_them[good], jit[kept][good])[0, 1])
                row[key + '_corr_ours_jitter'] = float(np.corrcoef(r_ours[good], jit[kept][good])[0, 1])
                row[key + '_corr_ap5_jitter'] = float(np.corrcoef(r_ap5[good], jit[kept][good])[0, 1])
                row[key + '_corr_ours_them'] = float(np.corrcoef(r_ours[good], r_them[good])[0, 1])
        rows.append(row)
        print({k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, 'speed1')
    df.to_csv(os.path.join(out, 'e12_stars.csv'), index=False)
    print('\nmedians over stars (ppm unless noted):')
    for c in df.columns:
        if c in ('tic', 'tmag'):
            continue
        vals = df[c].dropna()
        if len(vals):
            print(f'  {c:45s} n={len(vals):2d}  {np.nanmedian(vals):10.3f}')
