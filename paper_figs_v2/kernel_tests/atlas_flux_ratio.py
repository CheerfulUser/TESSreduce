"""For each Fausnaugh re-test SN: TESSreduce (baseline removed as in fausnaugh_bitmask_figure.py) vs ATLAS o with no
offset. Fit ATLAS o = a * TESS on 5-sigma ATLAS detections (8-hour TESS bins interpolated to the ATLAS epochs);
a = 1 means TESS and o agree in absolute flux. Also reports the ZTF g-r colour of the SN at those times."""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fausnaugh_retest import bin8, OUT

rows = []
for name in ['SN2019mrg', 'SN2020axk', 'SN2020bqr', 'SN2020dgc', 'SN2020ftl', 'SN2020ibs', 'SN2020jjf', 'SN2020kyx',
             'SN2020lek', 'SN2020zr', 'SN2021aazx', 'SN2021adah']:
    d = np.load(os.path.join(OUT, f'{name}.npz'))
    t, f = d['t_tr'], d['f_tr'] * 10 ** (-0.4 * (float(d['zp']) - 16.4))
    a = pd.read_csv(os.path.join(OUT, f'{name}_atlas.csv'))
    a = pd.DataFrame(dict(mjd=a.MJD, flux=a.uJy / 1e3, err=a.duJy / 1e3, fid=a.F))
    a = a[(a.fid == 'o') & (a.err < 3 * np.median(a.err[a.fid == 'o']))]
    zp = os.path.join(OUT, f'{name}_ztf.csv')
    z = pd.read_csv(zp) if os.path.exists(zp) else pd.DataFrame(columns=['mjd', 'flux', 'flux_e', 'fid'])
    z = z[np.isfinite(z.flux.astype(float))].rename(columns={'flux_e': 'err'})[['mjd', 'flux', 'err', 'fid']]
    g = pd.concat([a, z])
    g = g[(g.mjd > t.min()) & (g.mjd < t.max())]
    det = g[g.flux > 5 * g.err]
    first = det.mjd.min() - 1 if len(det) else t.max()
    f = f - np.nanmedian(f[t < first])
    tb, fb = bin8(t[np.isfinite(f)], f[np.isfinite(f)])
    s = a[(a.mjd > t.min()) & (a.mjd < t.max()) & (a.flux > 5 * a.err)]
    near = np.array([np.min(np.abs(tb - x)) < 1 / 6 for x in s.mjd])
    s = s[near]
    if len(s) < 3:
        rows.append(dict(name=name, n=len(s)))
        continue
    x = np.interp(s.mjd, tb, fb)
    w = s.err.values ** -2
    ratio = np.sum(w * x * s.flux) / np.sum(w * x * x)
    gr = np.nan
    zr, zg = z[z.fid == 'r'], z[z.fid == 'g']
    pairs = [(gg.flux, zr.flux.values[np.argmin(abs(zr.mjd.values - gg.mjd))]) for _, gg in zg.iterrows()
             if len(zr) and np.min(abs(zr.mjd.values - gg.mjd)) < 0.2 and t.min() < gg.mjd < t.max() and gg.flux > 0]
    pairs = [p for p in pairs if p[1] > 0]
    if pairs:
        gr = np.median([-2.5 * np.log10(p[0] / p[1]) for p in pairs])
    rows.append(dict(name=name, n=len(s), atlas_over_tess=ratio, mag_offset=-2.5 * np.log10(ratio), ztf_g_r=gr,
                     peak_o=s.flux.max()))
r = pd.DataFrame(rows)
print(r.round(3).to_string(index=False))
r.to_csv(os.path.join(OUT, 'atlas_flux_ratio.csv'), index=False)
