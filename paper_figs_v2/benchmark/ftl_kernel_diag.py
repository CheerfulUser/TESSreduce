"""SN 2020ftl, default (post-peak) reference: is the early drift a kernel under-fit? Per-frame kernel sum and second
moment through the sector; static bright stars' residual difference flux (ppm of their flux) in 8-h bins over the
first 3 days and later; the SN's early light curve; the sky level; for kernel sizes 5 and 7 and smoothing 1/13."""
import sys, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from fausnaugh_retest import bin8, VEC
from eval_reduction import EDGE
import tessreduce as tr
with contextlib.redirect_stdout(io.StringIO()):
    obs = tr.sn_lookup('2020ftl', time='disc')
o = next((o for o in obs if o[3]), obs[0])
for name, kw in (('kernel 5 per frame', {}), ('kernel 7 per frame', dict(kernel_size=7)), ('kernel 5 smoothed 13', dict(kernel_smooth=13)), ('no kernel', dict(kernel_match=False))):
    tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC, **kw)
    t = np.asarray(tess.mjd, float); td = t - t[0]; sky = np.nanmedian(np.nan_to_num(tess.bkg, nan=np.nan), axis=(1, 2))
    gaia = pd.read_csv(tess._catalogue_path) if tess._catalogue_path else None
    if gaia is None:
        from neighbour_regression import gaia_csv; tess._catalogue_path = gaia_csv('ftl', float(tess.ra), float(tess.dec)); gaia = pd.read_csv(tess._catalogue_path)
    gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561; ny, nx = tess.ref.shape
    stars = [i for i in np.argsort(gm) if np.isfinite(gm[i]) and gm[i] < 12.5 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1
             and not ((np.hypot(gx - gx[i], gy - gy[i]) < 3.5) & (np.hypot(gx - gx[i], gy - gy[i]) > 0) & (gm < gm[i] + 2)).any()][:20]
    R = []
    for i in stars:
        f, _ = tess.scene_photometry(float(gx[i]), float(gy[i]), diff=True, snap='fixed', neighbours=False, bkg_poly_order=1)
        R.append(np.asarray(f, float) / 10 ** (-0.4 * (gm[i] - float(tess.zp))))
    R = np.array(R); med = np.nanmedian(R, axis=0)
    def win(a, b): m = (td >= a) & (td < b); return 1e6 * np.nanmedian(med[m])
    f = np.asarray(tess.lc[1], float)
    line = f'{name:20s}: star residual (ppm of flux) day 0-0.5 {win(0, .5):+6.0f}, 0.5-1 {win(.5, 1):+6.0f}, 1-2 {win(1, 2):+6.0f}, 2-3 {win(2, 3):+6.0f}, 10-12 {win(10, 12):+6.0f}, 24-26 {win(24, 26):+6.0f} | SN 8-h: '
    tb, fb = bin8(td[np.isfinite(f)], f[np.isfinite(f)]); line += ' '.join(f'{v:.0f}' for v in fb[tb < 3]) + f' | sky day 0-1 {np.nanmedian(sky[td < 1]):.0f}, 24-26 {np.nanmedian(sky[(td > 24) & (td < 26)]):.0f}'
    if getattr(tess, 'delta_kernel', None) is not None:
        k = np.nan_to_num(tess.delta_kernel); s = k.sum(axis=(1, 2)); n = k.shape[1]; yy, xx = np.mgrid[:n, :n] - n // 2
        w2 = (k * (xx ** 2 + yy ** 2)).sum(axis=(1, 2)) / np.where(s != 0, s, np.nan)
        line += f' | kernel sum day 0-1 {np.nanmedian(s[td < 1]):.3f}, 10-12 {np.nanmedian(s[(td > 10) & (td < 12)]):.3f}, 24-26 {np.nanmedian(s[(td > 24) & (td < 26)]):.3f}; 2nd moment day 0-1 {np.nanmedian(w2[td < 1]):+.3f}, 24-26 {np.nanmedian(w2[(td > 24) & (td < 26)]):+.3f}'
    print(line, flush=True)
