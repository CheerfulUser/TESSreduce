"""E12b: is QLP's bright-star precision partly a denominator effect?

QLP writes SAP_FLUX = (dF_aperture + F_TIC) / F_TIC (Huang et al. 2020, step 7: difference flux plus the TIC-predicted
flux, then normalised). The fractional scatter is therefore scatter(dF) / F_TIC, with F_TIC = 10^(-0.4 (T - 20.44))
from the TESSMAG header, whatever flux the aperture actually holds. Here, for the bright stars with QLP light curves:
  F_TIC against our measured total flux (scene PRF fit, calibrated through the field zeropoint) and our aperture sums,
  QLP's dF scatter in counts (undoing the normalisation) against our own aperture dF scatter in counts,
  and the fractional precision each way (QLP as published, QLP renormalised by our measured flux).

usage: python3 -u e12b_qlp_denominator.py <tpf.fits> <label>
"""
import os
import sys
import numpy as np
import pandas as pd
import lightkurve as lk
from astropy.io import fits
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import precision, robust_std, VEC  # noqa: E402
from e12_pipeline_scaling import detrended, aperture  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

TMAG_MAX = 11.0
ZP_QLP = 20.44


def qlp_file(tic, sector):
    s = lk.search_lightcurve(f'TIC {tic}', author='QLP', sector=sector)
    if len(s) == 0:
        return None
    lc = s[0].download(flux_column='sap_flux', quality_bitmask='none')
    path = lc.meta.get('FILENAME')
    return lc, path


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
    inside = (x > 9) & (y > 9) & (x < nx - 10) & (y < ny - 10)
    cat, x, y = cat[inside], x[inside], y[inside]
    S = np.asarray(tess.shift, float)
    S[~np.isfinite(S)] = 0
    raw = np.asarray(tess.flux_raw, float) / tess.qe
    bkg_back = np.array([nd_shift(np.nan_to_num(tess.bkg[i]), [-S[i, 0], -S[i, 1]], mode='nearest', order=3) for i in range(len(raw))])
    sub = raw - bkg_back
    rows = []
    for k, c in enumerate(cat):
        tic, tmag = int(c['ID']), float(c['Tmag'])
        got = qlp_file(tic, sector)
        if got is None:
            continue
        lc, path = got
        hdr = fits.getheader(path, 0)
        f_tic = 10 ** (-0.4 * (hdr['TESSMAG'] - ZP_QLP))
        tq = np.asarray(lc.time.value, float) + 56999.5
        fq = np.asarray(lc.flux.value, float)
        q = np.asarray(lc.quality.value)
        okq = np.isfinite(fq) & (q == 0)
        lc_tr, _ = tess.diff_lc(diff=False, x=float(x[k]), y=float(y[k]), plot=False)
        f_scene = np.asarray(lc_tr[1], float)
        xr, yr = x[k] - S[:, 1], y[k] - S[:, 0]
        aps = {r: np.array([aperture(sub[i:i + 1], xr[i], yr[i], r, ann_in=r + 3, ann_out=r + 6)[0] for i in range(len(t))]) for r in (1, 2, 3)}
        # match frames
        j = np.abs(t[:, None] - tq[None, :]).argmin(axis=1)
        m = (np.abs(t - tq[j]) < 0.3 / 1440) & okq[j]
        dF_qlp = (fq[j][m] - 1) * f_tic                           # QLP difference flux in counts
        row = dict(tic=tic, tmag=tmag, tessmag_hdr=float(hdr['TESSMAG']), f_tic=f_tic, f_scene=float(np.nanmedian(f_scene)),
                   f_ap3x3=float(np.nanmedian(aps[1])), f_ap5x5=float(np.nanmedian(aps[2])), f_ap7x7=float(np.nanmedian(aps[3])),
                   zp_tess=float(tess.zp), n_common=int(m.sum()),
                   qlp_precision_published=precision(tq[okq], fq[okq]),
                   scene_precision=precision(t, f_scene), ap5x5_precision=precision(t, aps[2]), ap7x7_precision=precision(t, aps[3]))
        # fast scatter in counts (12-h detrended) for QLP dF and our aperture dF
        rq = detrended(t[m], fq[j][m]) * f_tic
        row['qlp_dF_fast_counts'] = robust_std(rq)
        for r, name in ((1, '3x3'), (2, '5x5'), (3, '7x7')):
            ra = detrended(t[m], aps[r][m]) * np.nanmedian(aps[r])
            row[f'ours_{name}_dF_fast_counts'] = robust_std(ra)
        rs = detrended(t[m], f_scene[m]) * np.nanmedian(f_scene)
        row['scene_dF_fast_counts'] = robust_std(rs)
        # QLP renormalised by our measured total flux instead of F_TIC
        row['qlp_precision_renorm_scene'] = row['qlp_precision_published'] * f_tic / row['f_scene']
        # like-for-like with QLP's own quality column (bit 13 ensemble flag): everything on the q == 0 frames
        row['qlp_precision_default_mask'] = precision(tq[np.isfinite(fq) & ((q & 17087) == 0)], fq[np.isfinite(fq) & ((q & 17087) == 0)])
        row['scene_precision_qlp_good_frames'] = precision(t[m], f_scene[m])
        row['ap3x3_precision_qlp_good_frames'] = precision(t[m], aps[1][m])
        row['ap5x5_precision_qlp_good_frames'] = precision(t[m], aps[2][m])
        row['n_qlp_flagged_4096'] = int(((q & 4096) > 0).sum())
        row['f_tic_over_scene'] = f_tic / row['f_scene']
        row['f_tic_over_7x7'] = f_tic / row['f_ap7x7']
        rows.append(row)
        print({k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, 'speed1')
    df.to_csv(os.path.join(out, 'e12b_stars.csv'), index=False)
    print(f'\n{len(df)} stars with QLP, T < {TMAG_MAX}; medians:')
    for c in df.columns:
        if c not in ('tic',):
            print(f'  {c:32s} {np.nanmedian(df[c]):12.3f}')
