"""G_RP -> TESS colour correction fitted to the Castelli-Kurucz models only, with the Calspec spectra as an independent
test (their residuals should be Gaussian with zero mean). Compares a polynomial in (BP-RP)_AB, order by leave-one-out
on the models, with a least-squares cubic spline whose interior knots sit at quantiles of the model colours; the
number of knots is the smallest whose leave-one-out mean squared error is within one standard error of the minimum
(the one-standard-error rule), so the curve is no more flexible than the models support; reports the Calspec residual distribution and any
systematic offset in the colour range the calibration uses."""
import os
import json
import numpy as np
from scipy import stats
from scipy.interpolate import LSQUnivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, 'data', 'gaia_composite.npz'))
t, bp, g, rp = d['mags'].T
src = d['src']
x = bp - rp
y = (t - rp) * 1e3
ck = src == 1
cal = (src == 0) & (x < 3)
o = np.argsort(x[ck])
xk, yk = x[ck][o], y[ck][o]
n = len(xk)


def loo(fp):
    r = []
    for k in range(n):
        m = np.ones(n, bool)
        m[k] = False
        r.append(yk[k] - fp(m, xk[k]))
    return float(np.sqrt(np.mean(np.square(r))))


poly_cv = {deg: loo(lambda m, x0, deg=deg: np.polyval(np.polyfit(xk[m], yk[m], deg), x0)) for deg in range(1, 8)}
deg = min(poly_cv, key=poly_cv.get)
pc = np.polyfit(xk, yk, deg)


def knots(nk, xx):
    return np.quantile(xx, np.linspace(0, 1, nk + 2)[1:-1])


def loo_mse(nk):
    e2 = []
    for k in range(n):
        m = np.ones(n, bool)
        m[k] = False
        e2.append((yk[k] - LSQUnivariateSpline(xk[m], yk[m], knots(nk, xk[m]), k=3)(xk[k])) ** 2)
    e2 = np.array(e2)
    return float(e2.mean()), float(e2.std() / np.sqrt(n))


xk = xk + np.arange(n) * 1e-9  # strictly increasing
spl_cv = {nk: loo_mse(nk) for nk in range(1, 9)}
best = min(spl_cv, key=lambda k: spl_cv[k][0])
nk_best = min(k for k in spl_cv if spl_cv[k][0] <= spl_cv[best][0] + spl_cv[best][1])
kn = knots(nk_best, xk)
spl = LSQUnivariateSpline(xk, yk, kn, k=3)
print('models: %d, BP-RP %.2f to %.2f' % (n, xk.min(), xk.max()))
print('polynomial leave-one-out rms by degree:', {k: round(v, 2) for k, v in poly_cv.items()}, '-> degree', deg)
print('spline leave-one-out MSE (mmag^2) by interior knots:', {k: '%.2f+-%.2f' % v for k, v in spl_cv.items()},
      '-> minimum at %d, one-SE choice %d' % (best, nk_best))
for lab, f in (('polynomial deg %d' % deg, lambda v: np.polyval(pc, v)), ('spline', spl)):
    inside = cal & (x >= xk.min()) & (x <= xk.max())
    r = y[inside] - f(x[inside])
    clip = np.abs(r - np.median(r)) < 5 * 1.4826 * np.median(np.abs(r - np.median(r)))
    rc = r[clip]
    sw = stats.shapiro(rc)
    print('%-18s Calspec (n=%d, %d >5 sigma excluded): mean %+.2f +- %.2f mmag, median %+.2f, std %.2f; Shapiro-Wilk p = %.2f' % (
        lab, clip.sum(), (~clip).sum(), rc.mean(), rc.std() / np.sqrt(len(rc)), np.median(rc), rc.std(), sw.pvalue))
    for lo, hi in ((-1, 0), (0, 0.5), (0.5, 1.9)):
        q = (x[inside][clip] >= lo) & (x[inside][clip] < hi)
        if q.sum():
            print('    BP-RP %.1f to %.1f: n=%d mean %+.2f mmag' % (lo, hi, q.sum(), rc[q].mean()))
json.dump(dict(poly_degree=deg, poly_coeff=pc.tolist(), poly_cv=poly_cv, spline_knots=kn.tolist(), spline_cv={k: v[0] for k, v in spl_cv.items()},
               colour_range=[float(xk.min()), float(xk.max())]),
          open(os.path.join(HERE, 'data', 'rp_colour_ck.json'), 'w'), indent=1)
