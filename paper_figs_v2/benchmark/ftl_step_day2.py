"""SN 2020ftl: the ~10-count step of the pre-explosion difference flux near day 2.3. Frame-by-frame over days 0.5-4:
SN diff flux, local pass-2 background (9x9 sum at the SN), sky, shifts, TPF quality flags, position offsets of the fit,
and the residual of the nearest static stars. Figure: figures/diag/ftl_step_day2.png"""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, prf_at
from tessreduce import scene_photom as sp
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'; SIZE = 9
z = np.load('data/ftl_orbit_step.npz'); t = z['t']; td = t - t[0]; S = z['shift']; flux = z['flux'].astype(float); ref = z['ref']; err = z['err'].astype(float); bkg = z['bkg'].astype(float)
tess = make_tess(TPF, 'ftl', {}); ny, nx = ref.shape; prf = prf_at(tess, nx / 2, ny / 2)
x0, y0 = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
h = SIZE // 2
def fit(x, y, order=1):
    xi, yi = int(round(x)), int(round(y))
    A, info = sp.build_design_matrix(prf, (SIZE - 1) / 2, (x - xi, y - yi), [], SIZE, poly_order=order, include_psf_derivatives=True)
    f, _, c = sp.fit_scene_lightcurve(flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1], A, pixel_err=err[:, yi - h:yi + h + 1, xi - h:xi + h + 1])
    i, j = info['derivatives']['target']
    return np.asarray(f, float), c[i] / np.nanmedian(np.abs(c[0]) + 1), c[j] / np.nanmedian(np.abs(c[0]) + 1), c
f1, ox, oy, c1 = fit(x0, y0, 1); f2, _, _, _ = fit(x0, y0, 2); f0, _, _, _ = fit(x0, y0, 0)
xi, yi = int(round(x0)), int(round(y0))
lb = bkg[:, yi - h:yi + h + 1, xi - h:xi + h + 1].sum(axis=(1, 2)); sky = np.nanmedian(bkg, axis=(1, 2))
hd = fits.open(TPF); tt = np.asarray(hd[1].data['TIME'], float) + 56999.5; q = np.asarray(hd[1].data['QUALITY']); qi = q[np.abs(t[:, None] - tt[None, :]).argmin(axis=1)]
m = (td > 0.5) & (td < 4) & np.isfinite(f1)
print('frames days 2.0-2.7: day, SN diff (order 0/1/2), local bkg 9x9 sum, sky, dx, dy, quality')
for k in np.flatnonzero(m & (td > 2.0) & (td < 2.7)):
    print(f'  {td[k]:5.3f} {f0[k]:+7.1f} {f1[k]:+7.1f} {f2[k]:+7.1f} {lb[k]:8.1f} {sky[k]:6.1f} {S[k, 1]:+.3f} {S[k, 0]:+.3f} {qi[k]:5d}')
d = np.hypot(z['real_x'] - x0, z['real_y'] - y0); near = np.argsort(d)[:4]
fig, ax = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
ax[0].plot(td[m], f1[m], '.', color='k', ms=3, label='order 1'); ax[0].plot(td[m], f2[m], '.', color='C1', ms=3, label='order 2'); ax[0].plot(td[m], f0[m], '.', color='c', ms=3, label='order 0'); ax[0].set_ylabel('SN diff flux (counts)'); ax[0].legend(fontsize=8)
ax[1].plot(td[m], lb[m], '.', color='k', ms=3); ax[1].set_ylabel('Local bkg 9x9 sum')
ax[2].plot(td[m], sky[m], '.', color='k', ms=3); ax[2].set_ylabel('Sky (counts/px)')
ax[3].plot(td[m], S[m, 1], '.', ms=3, label='dx'); ax[3].plot(td[m], S[m, 0], '.', ms=3, label='dy'); ax[3].set_ylabel('Shift (px)'); ax[3].legend(fontsize=8)
for k in near:
    f, _, _, _ = fit(z['real_x'][k], z['real_y'][k]); ax[4].plot(td[m], f[m] / np.nanmedian(np.abs(f[m]) + 1), '.', ms=3, label=f'T{z["real_mag"][k]:.1f} d={d[k]:.0f} px')
ax[4].set_ylabel('Star diff residual (norm.)'); ax[4].set_xlabel('Days since sector start'); ax[4].legend(fontsize=7)
fig.tight_layout(); fig.savefig('figures/diag/ftl_step_day2.png', dpi=130)
