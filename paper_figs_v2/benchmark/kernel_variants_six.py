"""Kernel-fit pixel selection (29 Oct lessons) on six cases: fqv, ghq, adw, cdj (pre-explosion rms, fqv step, ghq
bump), yzo (day-21 static-star step; SN diff step at day 21) and ftl (early 8-h rms vs ISIS, static-star orbit-1
residual). One reduction per target with kernel_match=False, then kernel_matching variants applied offline to the
pre-kernel cube: none / all catalogue pixels (current default) / min_ref 100, 300, 1000 / radius 25 / radius 25 +
min_ref 300. Light curves via diff_lc on each variant cube."""
import os, sys, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
import tessreduce as tr
from pipeline_figs import BASELINE
from neighbour_regression import gaia_csv
from ref_gradient_test import TPF as FQV_TPF, CAT as FQV_CAT
from fqv_psfmatch_test import metrics as fqv_metrics
from psf_width_test import bump
from compare_targets_v2 import stats, VEC
from fausnaugh_retest import bin8
from fields import FIELDS
from eval_reduction import EDGE
VARIANTS = [('no kernel', None), ('all catalogue px (default)', dict()), ('min_ref 100', dict(min_ref=100)), ('min_ref 300', dict(min_ref=300)),
            ('min_ref 1000', dict(min_ref=1000)), ('radius 25', dict(radius=25)), ('radius 25 + min_ref 300', dict(radius=25, min_ref=300))]
def build(name):
    kw = dict(calibrate=False, plot=False, verbose=0, vector_path=VEC, quality_bitmask='default', kernel_match=False)
    with contextlib.redirect_stdout(io.StringIO()):
        if name == 'sn2020fqv': r = tr.tessreduce(tpf=FQV_TPF, catalogue_path=FQV_CAT, **kw)
        elif name == 'yzo': r = tr.tessreduce(tpf=FIELDS['yzo']['tpf'], **kw); r._catalogue_path = gaia_csv('yzo', float(r.ra), float(r.dec))
        elif name == 'ftl':
            r = tr.tessreduce(tpf='/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits', **kw); r._catalogue_path = gaia_csv('ftl', float(r.ra), float(r.dec))
        else:
            COORD = {'sn2020ghq': (221.335125, 38.738419)}
            if name in COORD: ra, dec = COORD[name]
            else: d = np.load(f'data/{name}.npz', allow_pickle=True); ra, dec = float(d['ra']), float(d['dec'])
            r = tr.tessreduce(tpf=f'data/v1_tpf/{name}.fits', catalogue_path=gaia_csv(name, ra, dec), **kw)
    return r
def static_stars(r, n=20):
    gaia = pd.read_csv(r._catalogue_path); gx, gy = r.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
    ny, nx = r.ref.shape; x0, y0 = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]; out = []
    for i in np.argsort(gm):
        if not (np.isfinite(gm[i]) and gm[i] < 13 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1 and np.hypot(gx[i] - x0, gy[i] - y0) > 6): continue
        d = np.hypot(gx - gx[i], gy - gy[i])
        if ((d < 3.5) & (d > 0) & (gm < gm[i] + 2)).any(): continue
        out.append((float(gx[i]), float(gy[i])))
        if len(out) >= n: break
    return out
def star_resid(r, stars, ma, mb):
    """median over stars of (median diff flux in window b minus window a) / reference flux"""
    td = np.asarray(r.mjd, float) - np.nanmin(r.mjd); vals = []
    for x, y in stars:
        f, _ = r.scene_photometry(x, y, diff=True, snap='fixed', neighbours=False, bkg_poly_order=1); f = np.asarray(f, float)
        fr, _ = r.scene_photometry(x, y, diff=False, snap='fixed', neighbours=False, bkg_poly_order=1); fr = np.nanmedian(np.asarray(fr, float))
        vals.append(1e6 * (np.nanmedian(f[(td >= mb[0]) & (td < mb[1])]) - np.nanmedian(f[(td >= ma[0]) & (td < ma[1])])) / fr)
    return np.nanmedian(vals)
for name in (sys.argv[1:] or ['sn2020fqv', 'sn2020ghq', 'sn2020adw', 'sn2020cdj', 'yzo', 'ftl']):
    r = build(name); pre = r.flux.copy(); t = np.asarray(r.mjd, float); td = t - np.nanmin(t)
    stars = static_stars(r) if name in ('yzo', 'ftl') else None
    print(f'== {name}', flush=True)
    for lab, kw in VARIANTS:
        r.flux = pre.copy()
        if kw is not None:
            try: r.kernel_matching(diff=True, **kw)
            except RuntimeError as e: print(f'   {lab:28s}: {e}'); continue
        with contextlib.redirect_stdout(io.StringIO()): lc, _ = r.diff_lc(plot=False)
        f = np.asarray(lc[1], float)
        if name in BASELINE:
            lo, hi = BASELINE[name]; rms, drms, slope = stats(t, f, lo, hi); extra = ''
            if name == 'sn2020fqv': st, sl, r2, pk = fqv_metrics(t, f); extra = f' | step {st:+6.2f}'
            if name == 'sn2020ghq': extra = f' | bump {bump(t, f):+6.2f}'
            print(f'   {lab:28s}: pre rms {rms:6.2f} (detrended {drms:6.2f}), slope {slope:+6.2f}{extra}', flush=True)
        elif name == 'yzo':
            sr = star_resid(r, stars, (17, 20.5), (21.5, 25)); sn = np.nanmedian(f[(td > 21.5) & (td < 25)]) - np.nanmedian(f[(td > 17) & (td < 20.5)])
            print(f'   {lab:28s}: static-star day-21 step {sr:+6.0f} ppm | SN diff step {sn:+.4f} (lc units)', flush=True)
        else:
            sr = star_resid(r, stars, (24, 26), (1, 3)); ok = np.isfinite(f) & (td < 2.5); _, f8 = bin8(td[ok], f[ok])
            print(f'   {lab:28s}: static-star orbit-1 residual {sr:+6.0f} ppm | early 8-h rms {np.std(f8 - f8.mean()):6.3f} (lc units)', flush=True)
