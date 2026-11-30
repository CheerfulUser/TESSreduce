import sys, io, contextlib, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from fausnaugh_retest import bin8, VEC, isis_table
from scipy.interpolate import interp1d
import tessreduce as tr
with contextlib.redirect_stdout(io.StringIO()):
    obs = tr.sn_lookup('2020ftl', time='disc')
o = next((o for o in obs if o[3]), obs[0])
tab = isis_table(); sub = tab[tab.ID == 'SN2020ftl']; ti, fi = sub.BTJD.values + 56999.5, sub.rate.values; tbi, fbi = bin8(ti, fi)
for name, stop_day, kw in (('reference after peak (default)', None, {}), ('pre-explosion reference (first 3 d)', 3.0, {}), ('pre-explosion reference, kernel off', 3.0, dict(kernel_match=False))):
    tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC, reduce=False, **kw)
    t = np.asarray(tess.mjd, float); stop = int(np.searchsorted(t, t[0] + stop_day)) if stop_day else None
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce(ref_stop=stop)
    f = np.asarray(tess.lc[1], float); ok = np.isfinite(f); tb, fb = bin8(t[ok], f[ok]); eb = tb < tb.min() + 2
    common = (tb > tbi.min()) & (tb < tbi.max()); fi_c = interp1d(tbi, fbi, bounds_error=False)(tb[common]); g = np.isfinite(fi_c)
    c = np.linalg.lstsq(np.column_stack([fb[common][g], np.ones(g.sum())]), fi_c[g], rcond=None)[0]
    print(f'{name:40s}: ref day {t[int(tess.ref_ind)] - t[0]:.1f}; early 8-h rms {np.std(fb[eb] - np.mean(fb[eb])):.2f} counts = {np.std(fb[eb] - np.mean(fb[eb])) * c[0]:.2f} ISIS units (ISIS 6.54); per-frame early {np.nanstd(f[t < t[0] + 2]):.2f} counts; drift over first 2 d {np.median(fb[eb][-2:]) - np.median(fb[eb][:2]):+.1f} counts; shape residual {100 * np.std(fi_c[g] - np.column_stack([fb[common][g], np.ones(g.sum())]) @ c) / np.nanmax(fbi):.1f} %', flush=True)
