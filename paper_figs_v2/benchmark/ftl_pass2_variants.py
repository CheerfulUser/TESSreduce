"""SN 2020ftl: which pass-2 background component makes the -10 count PRF-shaped bump under the SN hole in the first
days (and its step at day 2.3)? The pass-2 input (aligned - reference) is rebuilt as flux + bkg from a reduction
without kernel matching, and background() pass 2 is rerun with components toggled by monkeypatching.
Per variant: PRF-shaped background component under the SN per window, SN diff step/drift, static-star residuals."""
import sys, io, contextlib, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, prf_at, reduce_quiet
from fausnaugh_retest import bin8
import tessreduce, tessreduce.helpers as H, tessreduce.adaptive_background as AB; trmod = sys.modules["tessreduce.tessreduce"]
from tessreduce import scene_photom as sp
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'; SIZE = 9
tess = make_tess(TPF, 'ftl', dict(kernel_match=False)); reduce_quiet(tess)
t = np.asarray(tess.mjd, float); td = t - t[0]; ny, nx = tess.ref.shape; prf = prf_at(tess, nx / 2, ny / 2)
x0, y0 = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
flux_in = np.asarray(tess.flux, float) + np.asarray(tess.bkg, float); err = np.asarray(tess.eflux, float) / np.asarray(tess.qe, float)
mask_orig = np.asarray(tess.mask).copy(); bkgmask_orig = np.asarray(tess._bkgmask).copy()
df = AB.get_tessvectors(tess.sector, tess.camera, data_path=tess._vector_path); ea, ma = AB._interpolate_angles(t, df)
sky = np.nanmedian(np.asarray(tess.bkg, float), axis=(1, 2))
for a, b in ((1, 2.3), (2.35, 3), (5, 6), (24, 26)):
    m = (td >= a) & (td < b); print(f'day {a}-{b}: earth angle {np.nanmedian(ea[m]):.1f}, moon {np.nanmedian(ma[m]):.1f}, pass-2 bkg median {np.nanmedian(sky[m]):.0f}')
z = np.load('data/ftl_orbit_step.npz'); rx, ry, rmag = z['real_x'], z['real_y'], z['real_mag']
def win(f, a, b): m = (td >= a) & (td < b); return np.nanmean(f[m])
def fit(cube, x, y, order=1):
    xi, yi = int(round(x)), int(round(y)); h = SIZE // 2
    A, _ = sp.build_design_matrix(prf, (SIZE - 1) / 2, (x - xi, y - yi), [], SIZE, poly_order=order, include_psf_derivatives=True)
    f, _, _ = sp.fit_scene_lightcurve(cube[:, yi - h:yi + h + 1, xi - h:xi + h + 1], A, pixel_err=err[:, yi - h:yi + h + 1, xi - h:xi + h + 1])
    return np.asarray(f, float)
fref = {}
for x, y in zip(rx, ry):
    xi, yi = int(round(x)), int(round(y)); h = SIZE // 2
    A, _ = sp.build_design_matrix(prf, (SIZE - 1) / 2, (x - xi, y - yi), [], SIZE, poly_order=1, include_psf_derivatives=True)
    fref[(x, y)] = np.linalg.lstsq(A, np.nan_to_num(np.asarray(tess.ref, float))[yi - h:yi + h + 1, xi - h:xi + h + 1].ravel(), rcond=None)[0][0]
from eval_reduction import empty_positions
import pandas as pd
empties = empty_positions(tess, pd.read_csv(tess._catalogue_path))[:40]
orig_fix = trmod.fix_background_anomalies
def run(label, hb=None, skip_fix=False, skip_temporal=False, skip_resid=False, smooth=None):
    def fix(bkg, mask, **kw):
        if skip_fix: return np.array(bkg), np.zeros(bkg.shape, bool), np.zeros(bkg.shape, bool)
        if hb is not None: kw['high_bkg_frames'] = np.full(len(bkg), hb, bool)
        if skip_resid: kw['flux'] = None
        if smooth is not None: kw['high_bkg_smooth'] = smooth
        return orig_fix(bkg, mask, **kw)
    trmod.fix_background_anomalies = fix
    class NoAB:
        def __init__(self, *a, **k): self._df = None
    orig = AB.AdaptiveBackground
    if skip_temporal: AB.AdaptiveBackground = NoAB
    tess.flux = flux_in.copy(); tess.mask = mask_orig.copy(); tess._bkgmask = bkgmask_orig.copy()
    with contextlib.redirect_stdout(io.StringIO()):
        tess.background(calc_qe=False, strap_iso=False, source_hunt=tess._sourcehunt, gauss_smooth=tess._bkg_gauss_sigma, interpolate=False, rerun_negative=False, rerun_diff=True, blend_dynamic=True)
    AB.AdaptiveBackground = orig; trmod.fix_background_anomalies = orig_fix
    bkg = np.asarray(tess.bkg, float); diff = flux_in - bkg
    fb = fit(bkg, x0, y0); f = fit(diff, x0, y0)
    ok = np.isfinite(f) & (td < 2.5); _, f8 = bin8(td[ok], f[ok])
    st = np.array([[1e6 * win(fit(diff, x, y), a, b) / fref[(x, y)] for a, b in ((1, 3), (10, 12), (24, 26))] for x, y in zip(rx, ry)])
    ff = np.array([fit(diff, x, y) for x, y in empties])
    fw = lambda a, b: np.nanmedian(np.abs(np.nanmean(ff[:, (td >= a) & (td < b)], axis=1)))
    print(f'   false flux at {len(empties)} empty positions, median |mean| counts: d1-2.3 {fw(1, 2.3):.2f}, d2.35-3 {fw(2.35, 3):.2f}, d5-6 {fw(5, 6):.2f}, d24-26 {fw(24, 26):.2f}')
    print(f'{label:34s}: PRF-shaped bkg under SN d1-2.3 {win(fb, 1, 2.3):+6.1f}, d2.35-3 {win(fb, 2.35, 3):+6.1f}, d5-6 {win(fb, 5, 6):+6.1f}, d24-26 {win(fb, 24, 26):+6.1f} | SN step {win(f, 2.35, 2.7) - win(f, 1.9, 2.29):+6.1f}, drift d5-6 minus d1-1.5 {win(f, 5, 6) - win(f, 1, 1.5):+6.1f}, early 8-h rms {np.std(f8 - f8.mean()):.2f} | star resid ppm d1-3 {np.median(st[:, 0]):+6.0f}, d10-12 {np.median(st[:, 1]):+6.0f}, d24-26 {np.median(st[:, 2]):+6.0f}', flush=True)
run('default pass 2')
run('default, high_bkg_smooth=4', smooth=4.0)
run('high_bkg_frames all False', hb=False)
run('high_bkg all True, smooth 4', hb=True, smooth=4.0)
np.savez_compressed('data/ftl_pass2_hbfalse.npz', t=t, flux=(flux_in - np.asarray(tess.bkg, float)).astype(np.float32)) if False else None
