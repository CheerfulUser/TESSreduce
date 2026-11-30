"""TOI-519 b radius ratio k from every TESS light curve, with the transit geometry fixed to the ground-based
multicolour solution of Parviainen et al. (2021, Table 3: P, T0, a/R*, b), so k is directly comparable with their
ground-based k_app = 0.2939 +- 0.0037 (k_true = 0.298, 5-95% 0.290-0.315).

Free: k, quadratic limb darkening (Kipping q1, q2, uniform), out-of-transit level. The model is integrated over each
light curve's exposure time. Per-point uncertainty = robust out-of-transit scatter of that light curve. Only data
within +-3 h of mid-transit are used. Sampler: nautilus."""
import json
import os
import numpy as np
import batman
from nautilus import Prior, Sampler

P = 1.2652328
T0 = 2458491.8771169 - 2400000.5
A_RS = 10.11
B = 0.19
INC = np.degrees(np.arccos(B / A_RS))
WINDOW = 3 / 24
EXPTIME = {7: dict(spoc_2min=120, default=1800), 61: dict(spoc_2min=120, default=200)}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def fit(t, f, exptime):
    phase = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    sel = np.abs(phase) < WINDOW
    t, f = t[sel], f[sel]
    oot = np.abs(phase[sel]) > 1.5 * 1.2332 / 24 / 2 + 0.01
    f = f / np.nanmedian(f[oot])
    sig = 1.4826 * np.nanmedian(np.abs(f[oot] - np.nanmedian(f[oot])))
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w, pm.u, pm.limb_dark = T0, P, 0.3, A_RS, INC, 0.0, 90.0, [0.3, 0.3], 'quadratic'
    ss = max(int(np.ceil(exptime / 60)), 1)
    m = batman.TransitModel(pm, t, supersample_factor=ss if ss > 1 else 1, exp_time=exptime / 86400)

    def loglike(p):
        k, q1, q2, f0 = p['k'], p['q1'], p['q2'], p['f0']
        pm.rp = k
        sq = np.sqrt(q1)
        pm.u = [2 * sq * q2, sq * (1 - 2 * q2)]
        r = f - f0 * m.light_curve(pm)
        return -0.5 * np.sum((r / sig) ** 2)

    prior = Prior()
    prior.add_parameter('k', dist=(0.1, 0.5))
    prior.add_parameter('q1', dist=(0.0, 1.0))
    prior.add_parameter('q2', dist=(0.0, 1.0))
    prior.add_parameter('f0', dist=(0.95, 1.05))
    s = Sampler(prior, loglike, n_live=500)
    s.run(verbose=False)
    pts, logw, _ = s.posterior()
    w = np.exp(logw - logw.max())
    w /= w.sum()
    k = pts[:, 0]
    o = np.argsort(k)
    c = np.cumsum(w[o])
    q = [float(k[o][np.searchsorted(c, x)]) for x in (0.16, 0.5, 0.84)]
    return dict(k16=q[0], k50=q[1], k84=q[2], n=int(sel.sum()), sigma=float(sig), exptime=exptime)


if __name__ == '__main__':
    res = {}
    for sector in (7, 61):
        d = np.load(os.path.join(OUT, f'toi519_s{sector}.npz'))
        for key in [k[2:] for k in d.files if k.startswith('t_') and k != 't_spoc_2min_binned']:
            exp = EXPTIME[sector].get(key, EXPTIME[sector]['default'])
            r = fit(np.asarray(d[f't_{key}'], float), np.asarray(d[f'f_{key}'], float), exp)
            res[f's{sector}_{key}'] = r
            print('sector %2d %-18s k = %.4f -%.4f +%.4f  (k^2 = %.4f; n=%d, sigma=%.4f, exp %ds)' % (
                sector, key, r['k50'], r['k50'] - r['k16'], r['k84'] - r['k50'], r['k50'] ** 2, r['n'], r['sigma'], exp), flush=True)
    with open(os.path.join(OUT, 'toi519_k_fit.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
