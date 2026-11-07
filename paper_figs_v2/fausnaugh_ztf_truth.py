"""Ground truth for the Fausnaugh et al. (2023) re-test: ZTF light curves (ALeRCE, via tessreduce.ground) of each
supernova. Each TESS light curve (ISIS and current TESSreduce, 8-hour bins) is fitted to the ZTF r-band flux in the
sector window with a scale and an offset; the rms of the ZTF residuals (relative to the ZTF peak in the window) says
which TESS light curve follows the independent ground-based data. Only ZTF detections inside the TESS coverage are
used, and a light curve is only scored with at least 5 ZTF points."""
import os
import glob
import numpy as np
import pandas as pd
from tessreduce.ground_tools import ground
from fausnaugh_retest import bin8, OUT


def ztf_lc(name, ra, dec):
    path = os.path.join(OUT, f'{name}_ztf.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    g = ground(ra=ra, dec=dec)
    try:
        g.get_ztf_data()
    except Exception:
        return None
    if g.ztf is None or len(g.ztf) == 0:
        return None
    g.to_flux(flux_type='mjy')
    g.ztf.to_csv(path, index=False)
    return g.ztf


rows = []
for f in sorted(glob.glob(os.path.join(OUT, 'SN*.npz'))):
    name = os.path.basename(f)[:-4]
    d = np.load(f)
    import io
    import contextlib
    import tessreduce as tr
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obs = tr.sn_lookup(name.replace('SN', ''), time='disc')
    ra, dec = float(obs[0][0]), float(obs[0][1])
    z = ztf_lc(name, ra, dec)
    row = dict(name=name)
    if z is None:
        row['note'] = 'no ZTF data'
        rows.append(row)
        print(f'{name:10s} no ZTF data', flush=True)
        continue
    t2, f2 = d['t_tr'], d['f_tr']
    ok = np.isfinite(f2)
    lo, hi = t2[ok].min(), t2[ok].max()
    for band in ('r', 'g'):
        s = z[(z.fid == band) & np.isfinite(z.flux) & (z.mjd > lo) & (z.mjd < hi)]
        if len(s) < 5:
            row[f'n_{band}'] = len(s)
            continue
        zt, zf = s.mjd.values, s.flux.values
        row[f'n_{band}'] = len(s)
        for lab, (tt, ff) in (('isis', (d['t_isis'], d['f_isis'])), ('tr', (t2[ok], f2[ok]))):
            m = np.isfinite(ff) & (tt > lo) & (tt < hi)
            tb, fb = bin8(tt[m], ff[m])
            x = np.interp(zt, tb, fb)
            A = np.column_stack([x, np.ones_like(x)])
            c = np.linalg.lstsq(A, zf, rcond=None)[0]
            row[f'{lab}_{band}_resid'] = float(np.std(zf - A @ c) / np.nanmax(zf))
            row[f'{lab}_{band}_scale'] = float(c[0])
    rows.append(row)
    print('%-10s ZTF r n=%-3s g n=%-3s | ZTF residual (frac of peak): r ISIS %s TR %s | g ISIS %s TR %s' % (
        name, row.get('n_r', 0), row.get('n_g', 0),
        *[('%.3f' % row[k]) if k in row else '  -  ' for k in ('isis_r_resid', 'tr_r_resid', 'isis_g_resid', 'tr_g_resid')]),
        flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ztf_truth.csv'), index=False)
