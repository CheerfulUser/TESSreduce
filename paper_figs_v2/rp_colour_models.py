"""Functional forms for the G_RP -> TESS AB colour correction, compared by leave-one-out cross-validation on the
synthetic photometry of Calspec spectra and Castelli-Kurucz models (data/gaia_composite.npz):
  poly4     4th-order polynomial in BP-RP (previous fit)
  spline    smoothing spline in BP-RP, smoothing factor chosen by leave-one-out
  2-colour  polynomial in (BP-RP, G-RP): G-RP at fixed BP-RP tracks line strength and gravity (white dwarfs,
            B and A stars), which one colour cannot separate; total degree chosen by leave-one-out
The red Calspec spectrum (BP-RP = 4.4), alone at that colour, is excluded."""
import os
import json
import numpy as np
from scipy.interpolate import UnivariateSpline
from paper_style import plt, fig_width, save

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, 'data', 'gaia_composite.npz'))
t, bp, g, rp = d['mags'].T
src = d['src']
use = (bp - rp) < 3
x1, x2, y = (bp - rp)[use], (g - rp)[use], ((t - rp) * 1e3)[use]
lib = src[use]
o = np.argsort(x1)
x1, x2, y, lib = x1[o], x2[o], y[o], lib[o]
n = len(y)


def design(a, b, deg):
    return np.column_stack([a ** i * b ** j for i in range(deg + 1) for j in range(deg + 1 - i)])


def loo(fit_predict):
    r = np.empty(n)
    for k in range(n):
        m = np.ones(n, bool)
        m[k] = False
        r[k] = y[k] - fit_predict(m, k)
    return r


def spline_fp(s):
    def f(m, k):
        xs, ys = x1[m], y[m]
        xs = xs + np.arange(len(xs)) * 1e-9  # strictly increasing for UnivariateSpline
        return float(UnivariateSpline(xs, ys, k=3, s=s)(x1[k]))
    return f


def twocol_fp(deg):
    def f(m, k):
        c = np.linalg.lstsq(design(x1[m], x2[m], deg), y[m], rcond=None)[0]
        return float(design(x1[k:k + 1], x2[k:k + 1], deg) @ c)
    return f


poly_fp = lambda m, k: float(np.polyval(np.polyfit(x1[m], y[m], 4), x1[k]))
results = {'poly4': loo(poly_fp)}
s_grid = n * np.array([0.5, 1, 2, 4, 8, 16, 32])
s_rms = {float(s): float(np.sqrt(np.mean(loo(spline_fp(s)) ** 2))) for s in s_grid}
s_best = min(s_rms, key=s_rms.get)
results['spline'] = loo(spline_fp(s_best))
d_rms = {deg: float(np.sqrt(np.mean(loo(twocol_fp(deg)) ** 2))) for deg in range(1, 6)}
d_best = min(d_rms, key=d_rms.get)
results['2-colour'] = loo(twocol_fp(d_best))
print('spline leave-one-out rms by smoothing:', {round(k / n, 1): round(v, 2) for k, v in s_rms.items()}, '(s/n)')
print('2-colour leave-one-out rms by degree:', {k: round(v, 2) for k, v in d_rms.items()})
red = x1 > 0.3
for k, r in results.items():
    print('%-9s leave-one-out rms: all %.2f mmag, BP-RP > 0.3 %.2f mmag (n=%d), max |resid| %.1f' % (
        k, np.sqrt(np.mean(r ** 2)), np.sqrt(np.mean(r[red] ** 2)), red.sum(), np.abs(r).max()))
json.dump(dict(spline_s=s_best, spline_rms=s_rms, twocol_degree=d_best, twocol_rms=d_rms,
               loo_rms={k: float(np.sqrt(np.mean(r ** 2))) for k, r in results.items()}),
          open(os.path.join(HERE, 'data', 'rp_colour_models.json'), 'w'), indent=1)

fig, axs = plt.subplots(1, 3, figsize=(3 * fig_width, 1 * fig_width), sharey=True, constrained_layout=True)
for ax, (k, r) in zip(axs, results.items()):
    for lab, m, col in (('Calspec', lib == 0, 'k'), ('Castelli--Kurucz', lib == 1, 'royalblue')):
        ax.plot(x1[m], r[m], 'o', color=col, ms=3, label=lab)
    ax.axhline(0, color='red', lw=1.5)
    ax.set_xlabel(r'$G_{BP}-G_{RP}$ (AB mag)')
    ax.text(0.04, 0.9, '%s: rms %.1f mmag' % (k.replace('poly4', 'Order-4 polynomial').replace('spline', 'Spline')
                                               .replace('2-colour', f'Two-colour, degree {d_best}'),
                                             np.sqrt(np.mean(r ** 2))), transform=ax.transAxes)
axs[0].set_ylabel('Leave-one-out residual (mmag)')
axs[0].legend(frameon=False, loc='lower left')
save(fig, 'rp_colour_models_v2.pdf')
