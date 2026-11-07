"""SN 2020ftl (S23): pre-explosion noise of TESSreduce variants against ISIS, all in ISIS units via the fitted scale."""
import os, sys, io, contextlib, numpy as np
sys.path.insert(0, '.')
from fausnaugh_retest import isis_table, bin8, VEC
from scipy.interpolate import interp1d
import tessreduce as tr
tab = isis_table(); sub = tab[tab.ID == 'SN2020ftl']; ti, fi = sub.BTJD.values + 56999.5, sub.rate.values
with contextlib.redirect_stdout(io.StringIO()):
    obs = tr.sn_lookup('2020ftl', time='disc')
o = next((o for o in obs if o[3]), obs[0]); ra, dec, sec = float(o[0]), float(o[1]), int(o[2])
tbi, fbi = bin8(ti, fi); early_i = tbi < tbi.min() + 2
print(f'ISIS: early 8-h rms {np.std(fbi[early_i] - np.mean(fbi[early_i])):.2f} (rate units), per-frame early scatter {np.nanstd(fi[ti < ti.min() + 2]):.2f}, peak {np.nanmax(fbi):.0f}')
variants = {'default (weighted scene, kernel)': {}, 'kernel off': dict(kernel_match=False), 'aperture photometry': dict(phot_method='aperture'),
            'scene, bkg order 0': dict(scene_order=0), 'scene, no neighbours': dict(no_neighbours=True)}
for name, kw in variants.items():
    order = kw.pop('scene_order', None); nonb = kw.pop('no_neighbours', False)
    tess = tr.tessreduce(ra=ra, dec=dec, sector=sec, plot=False, verbose=0, vector_path=VEC, **kw)
    if order is not None or nonb:
        x, y = tess.wcs.all_world2pix(tess.ra, tess.dec, 0)
        f, e = tess.scene_photometry(float(x), float(y), diff=True, snap='fixed', neighbours=not nonb, bkg_poly_order=order)
        t = np.asarray(tess.mjd, float); f = np.asarray(f, float)
    else:
        t, f = np.asarray(tess.lc[0], float), np.asarray(tess.lc[1], float)
    ok = np.isfinite(f); t, f = t[ok], f[ok]
    tb, fb = bin8(t, f); common = (tb > tbi.min()) & (tb < tbi.max()); fi_c = interp1d(tbi, fbi, bounds_error=False)(tb[common]); g = np.isfinite(fi_c)
    c = np.linalg.lstsq(np.column_stack([fb[common][g], np.ones(g.sum())]), fi_c[g], rcond=None)[0]
    early = tb < tb.min() + 2; rms8 = np.std(fb[early] - np.mean(fb[early])) * c[0]; pf = np.nanstd(f[t < t.min() + 2]) * c[0]
    print(f'{name:32s}: early 8-h rms {rms8:6.2f}, per-frame early scatter {pf:6.2f} (ISIS units, scale {c[0]:.3f}); shape residual {100 * np.std(fi_c[g] - np.column_stack([fb[common][g], np.ones(g.sum())]) @ c) / np.nanmax(fbi):.1f} %', flush=True)
    if name.startswith('default'):
        print(f'   target position ({float(x) if order is not None else tess.wcs.all_world2pix(tess.ra, tess.dec, 0)[0]:.1f}), scene neighbours: {getattr(tess, "_scene_neighbours", None)}, bkg order {getattr(tess, "_scene_bkg_order", None)}, zp {tess.zp:.3f}', flush=True)
