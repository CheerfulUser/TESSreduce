"""Precision of every published light curve in a folder for each flux column (TESS-SPOC: SAP, PDCSAP; QLP: SAP, DET),
with the same metric as precision_cut.py. Usage: python precision_published_columns.py PUBLISHED_DIR OUT_CSV"""
import os
import sys
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import median_filter


def precision(t, f):
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    t, f = t[ok], f[ok] / np.nanmedian(f[ok])
    if len(t) < 100:
        return np.nan
    dt = np.median(np.diff(t))
    trend = median_filter(f, size=max(int(round(0.5 / dt)) | 1, 3), mode='nearest')
    r = f / trend
    edges = np.arange(t.min(), t.max() + 1 / 24, 1 / 24)
    i = np.digitize(t, edges)
    rb = np.array([np.mean(r[i == k]) for k in np.unique(i) if (i == k).sum() >= 0.5 / 24 / dt])
    return 1e6 * 1.4826 * np.median(np.abs(rb - np.median(rb)))


folder, out = sys.argv[1:3]
rows = []
for name in sorted(os.listdir(folder)):
    if not name.endswith('.fits') or '_' not in name:
        continue
    author, tic = name[:-5].rsplit('_', 1)
    try:
        with fits.open(os.path.join(folder, name)) as h:
            d = h[1].data
            q = d['QUALITY'] == 0
            t = np.asarray(d['TIME'], float)[q]
            row = dict(tic=int(tic), author=author)
            for col in ('SAP_FLUX', 'PDCSAP_FLUX', 'DET_FLUX', 'KSPSAP_FLUX', 'SYS_RM_FLUX'):
                if col in d.columns.names:
                    row[col.lower() + '_ppm'] = precision(t, np.asarray(d[col], float)[q])
            rows.append(row)
    except Exception as err:
        rows.append(dict(tic=int(tic), author=author, error=str(err)[:100]))
pd.DataFrame(rows).to_csv(out, index=False)
print('done', len(rows))
