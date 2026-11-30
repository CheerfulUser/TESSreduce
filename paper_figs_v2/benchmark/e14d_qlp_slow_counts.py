"""E14d: is QLP's smaller slow drift real, or its TIC denominator? Compare in counts, which the denominator cannot change.

For the bright TOI-519 stars with cached QLP light curves: QLP slow difference flux dF_slow = (SAP - 1) F_TIC
(12-h running median, counts) against our 3x3 aperture's slow dF (counts, same frames) and our scene fit's. If QLP's
slow dF in counts is as small as its fractional drift implies, the stability is in their photometry (reference
subtraction + annulus); if it matches ours in counts, it was the denominator.

usage: python3 -u e14d_qlp_slow_counts.py <tpf.fits> <label>
"""
import glob
import os
import sys
import json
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
from e14c_slow_scale_pipelines import cached  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

tpf, label = sys.argv[1:3]
tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
tess.reduce()
t = np.asarray(tess.mjd, float)
files = cached(int(tess.sector))
pos = {int(r['tic']): (r['x'], r['y'], r['tmag']) for r in json.load(open(os.path.join(FIGS, 'data', 'precision_toi519_s61.json')))}
ny, nx = tess.ref.shape
use = [tic for tic in files if 'QLP' in files[tic] and tic in pos and pos[tic][2] < 12.5 and 8 < pos[tic][0] < nx - 9 and 8 < pos[tic][1] < ny - 9]
S = np.asarray(tess.shift, float)
S[~np.isfinite(S)] = 0
raw = np.asarray(tess.flux_raw, float) / tess.qe
bkg_back = np.array([nd_shift(np.nan_to_num(tess.bkg[i]), [-S[i, 0], -S[i, 1]], mode='nearest', order=3) for i in range(len(t))])
sub = raw - bkg_back
dt = np.nanmedian(np.diff(t))
w = max(int(round(0.5 / dt)) | 1, 3)


def slow(x):
    return median_filter(x, size=w, mode='nearest')


def one(tic):
    x, y, tm = pos[tic]
    f, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False)
    f = np.asarray(f[1], float)
    xr, yr = x - S[:, 1], y - S[:, 0]
    ap = np.array([aperture(sub[i:i + 1], xr[i], yr[i], 1)[0] for i in range(len(t))])
    d = fits.getdata(files[tic]['QLP'], 1)
    hdr = fits.getheader(files[tic]['QLP'], 0)
    f_tic = 10 ** (-0.4 * (hdr['TESSMAG'] - 20.44))
    q = np.asarray(d['QUALITY']) == 0
    tq = np.asarray(d['TIME'], float)[q] + 56999.5
    sap = np.asarray(d['SAP_FLUX'], float)[q]
    j = np.abs(t[:, None] - tq[None, :]).argmin(axis=1)
    m = (np.abs(t - tq[j]) < 0.3 / 1440) & np.isfinite(sap[j]) & np.isfinite(f) & np.isfinite(ap)
    if m.sum() < 300:
        return None
    dq = (sap[j][m] - 1) * f_tic                      # QLP difference flux in counts
    da = ap[m] - np.nanmedian(ap[m])
    ds = f[m] - np.nanmedian(f[m])
    return dict(tic=tic, tmag=tm, f_tic=f_tic, f_scene=float(np.nanmedian(f)), f_ap=float(np.nanmedian(ap)),
                qlp_slow_counts=float(np.std(slow(dq))), ap3_slow_counts=float(np.std(slow(da))), scene_slow_counts=float(np.std(slow(ds))),
                qlp_slow_frac=float(np.std(slow(dq)) / f_tic), ap3_slow_frac=float(np.std(slow(da)) / np.nanmedian(ap)),
                scene_slow_frac=float(np.std(slow(ds)) / np.nanmedian(f)),
                corr_qlp_ap3=float(np.corrcoef(slow(dq), slow(da))[0, 1]), corr_qlp_scene=float(np.corrcoef(slow(dq), slow(ds))[0, 1]))


rows = [r for r in Parallel(n_jobs=8, backend='threading')(delayed(one)(tic) for tic in use) if r]
df = pd.DataFrame(rows)
df.to_csv(os.path.join(FIGS, 'data', 'benchmark', 'eval', label, 'weighted', 'e14d_stars.csv'), index=False)
print(f'{len(df)} stars; medians:')
for c in df.columns:
    if c != 'tic':
        print(f'  {c:20s} {np.nanmedian(df[c]):12.3f}')
print('ratio of slow dF in counts, QLP / ours 3x3: median %.2f (IQR %.2f-%.2f); QLP / ours scene: %.2f' % (
    np.nanmedian(df.qlp_slow_counts / df.ap3_slow_counts), *np.nanpercentile(df.qlp_slow_counts / df.ap3_slow_counts, [25, 75]),
    np.nanmedian(df.qlp_slow_counts / df.scene_slow_counts)))
