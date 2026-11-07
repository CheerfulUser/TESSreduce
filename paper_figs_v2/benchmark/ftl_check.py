import sys, io, contextlib, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from fausnaugh_retest import bin8, VEC, isis_table
from scipy.interpolate import interp1d
import tessreduce as tr
with contextlib.redirect_stdout(io.StringIO()):
    obs = tr.sn_lookup('2020ftl', time='disc')
o = next((o for o in obs if o[3]), obs[0])
tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC)
t, f = np.asarray(tess.lc[0], float), np.asarray(tess.lc[1], float); ok = np.isfinite(f)
print('frames', len(t), 'finite', ok.sum(), 'first/last day', 0, round(t.max() - t.min(), 1), 'bkg finite fraction', np.isfinite(tess.bkg).mean(), 'bkg median', np.nanmedian(tess.bkg))
tb, fb = bin8(t[ok], f[ok]); early_b = tb < tb.min() + 2
print('method A (bin whole LC, early bins): n bins', early_b.sum(), '8-h rms %.2f' % np.std(fb[early_b] - np.mean(fb[early_b])), 'bin values', np.round(fb[early_b], 1))
early = t < t.min() + 2; tb2, fb2 = bin8(t[early & ok], f[early & ok])
print('method B (early frames, then bin): n bins', len(fb2), '8-h rms %.2f' % np.std(fb2 - np.mean(fb2)), 'bin values', np.round(fb2, 1))
print('per-frame early scatter %.2f, n early frames %d, median early flux %.2f' % (np.nanstd(f[early]), early.sum(), np.nanmedian(f[early])))
tab = isis_table(); sub = tab[tab.ID == 'SN2020ftl']; ti, fi = sub.BTJD.values + 56999.5, sub.rate.values
print('ISIS early (first 2 d of ISIS): per-frame scatter %.2f, 8-h rms %.2f; ISIS starts %.1f d after our first frame; our LC day of explosion rise ~ first bin > 5 sigma:' % (np.nanstd(fi[ti < ti.min() + 2]), np.std(bin8(ti[ti < ti.min() + 2], fi[ti < ti.min() + 2])[1] - np.mean(bin8(ti[ti < ti.min() + 2], fi[ti < ti.min() + 2])[1])), ti.min() - t.min()), tb[np.flatnonzero(fb > 5 * np.std(fb[early_b]))[:1]] - t.min() if (fb > 5 * np.std(fb[early_b])).any() else None)
