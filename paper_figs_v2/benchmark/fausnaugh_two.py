"""SN 2020bqr and SN 2020jjf with and without kernel matching (new weighted fit in both): early rms and shape residual vs ISIS."""
import os, sys, io, contextlib, numpy as np
sys.path.insert(0, '.')
from fausnaugh_retest import isis_table, bin8, tlim, VEC
from scipy.interpolate import interp1d
import tessreduce as tr
tab = isis_table()
for name in ('SN2020bqr', 'SN2020jjf'):
    with contextlib.redirect_stdout(io.StringIO()):
        obs = tr.sn_lookup(name.replace('SN', ''), time='disc')
    o = next((o for o in obs if o[3]), obs[0]); ra, dec, sec = float(o[0]), float(o[1]), int(o[2])
    sub = tab[tab.ID == name]; ti, fi = sub.BTJD.values + 56999.5, sub.rate.values
    for km in (True, False):
        tess = tr.tessreduce(ra=ra, dec=dec, sector=sec, plot=False, verbose=0, vector_path=VEC, kernel_match=km)
        t, f = np.asarray(tess.lc[0], float), np.asarray(tess.lc[1], float); ok = np.isfinite(f); t, f = t[ok], f[ok]
        tb, fb = bin8(t, f); tbi, fbi = bin8(ti, fi); early = tb < tb.min() + 2
        common = (tb > tbi.min()) & (tb < tbi.max()); fi_c = interp1d(tbi, fbi, bounds_error=False)(tb[common]); g = np.isfinite(fi_c)
        A = np.column_stack([fb[common][g], np.ones(g.sum())]); c = np.linalg.lstsq(A, fi_c[g], rcond=None)[0]
        print(f'{name} S{sec} kernel={km}: early rms {np.std(fb[early] - np.mean(fb[early])):.4f}, shape residual {100 * np.std(fi_c[g] - A @ c) / np.nanmax(fbi):.1f} % of peak (scale {c[0]:.3f})', flush=True)
