"""SN 2020ftl: kernel-fit variants on the pre-kernel cube (default post-peak reference): which pixels/weights give a
kernel that removes the orbit-1 mismatch for ordinary stars? Static-star residual (ppm of flux) per window, the SN's
pre-explosion 8-h rms, kernel sums, and the fraction of frames whose kernel failed."""
import sys, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from fausnaugh_retest import bin8, VEC
from eval_reduction import EDGE
from neighbour_regression import gaia_csv
import tessreduce as tr
from tessreduce.delta_function_fitting import match_kernels
with contextlib.redirect_stdout(io.StringIO()):
    obs = tr.sn_lookup('2020ftl', time='disc')
o = next((o for o in obs if o[3]), obs[0])
tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC, kernel_match=False)
t = np.asarray(tess.mjd, float); td = t - t[0]; ny, nx = tess.ref.shape
tess._catalogue_path = tess._catalogue_path or gaia_csv('ftl', float(tess.ra), float(tess.dec)); gaia = pd.read_csv(tess._catalogue_path)
gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0); gm = gaia['RPmag'].values + 0.3561
stars = [i for i in np.argsort(gm) if np.isfinite(gm[i]) and gm[i] < 12.5 and EDGE < gx[i] < nx - EDGE - 1 and EDGE < gy[i] < ny - EDGE - 1
         and not ((np.hypot(gx - gx[i], gy - gy[i]) < 3.5) & (np.hypot(gx - gx[i], gy - gy[i]) > 0) & (gm < gm[i] + 2)).any()][:20]
images = tess.flux + tess.ref; ref = np.nan_to_num(tess.ref)
x0, y0 = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
yy, xx = np.mgrid[:ny, :nx]; mask = np.asarray(tess.mask); mask = mask[0] if mask.ndim == 3 else mask
base = ((mask & 1) > 0) & ((mask & 4) == 0) & (np.hypot(xx - x0, yy - y0) > 4) & (yy >= 2) & (yy < ny - 2) & (xx >= 2) & (xx < nx - 2)
nan_frac = np.mean(~np.isfinite(images), axis=(1, 2)); print(f'frames with any NaN pixel: {np.mean(nan_frac > 0) * 100:.0f} %; day 0-1: {np.mean(nan_frac[td < 1] > 0) * 100:.0f} % (median NaN fraction {np.median(nan_frac[td < 1]):.3f})', flush=True)
flux_cube0 = tess.flux.copy()
variants = {'current (uniform, all catalogue pixels)': (base, None), 'unsaturated only (ref < 2000)': (base & (ref < 2000), None),
            'moderate stars (ref 50-2000)': (base & (ref < 2000) & (ref > 50), None), 'weights 1/ref (Poisson)': (base, 1.0 / np.maximum(ref, 1)),
            'weights 1/ref^2 (equal stars)': (base, 1.0 / np.maximum(ref, 1) ** 2)}
def eval_cube(diff, label, kernels=None):
    tess.flux = diff
    R = []
    for i in stars:
        f, _ = tess.scene_photometry(float(gx[i]), float(gy[i]), diff=True, snap='fixed', neighbours=False, bkg_poly_order=1)
        R.append(np.asarray(f, float) / 10 ** (-0.4 * (gm[i] - float(tess.zp))))
    med = np.nanmedian(np.array(R), axis=0)
    def win(a, b): m = (td >= a) & (td < b); return 1e6 * np.nanmedian(med[m])
    fsn, _ = tess.scene_photometry(x0, y0, diff=True, snap='fixed'); fsn = np.asarray(fsn, float); ok = np.isfinite(fsn) & (td < 2.5)
    tb, fb = bin8(td[ok], fsn[ok]); e8 = np.std(fb - np.mean(fb))
    ks = '' if kernels is None else f' | kernel sum day 1-3 {np.nanmedian(np.nan_to_num(kernels).sum(axis=(1, 2))[(td > 1) & (td < 3)]):.4f}, 10-12 {np.nanmedian(np.nan_to_num(kernels).sum(axis=(1, 2))[(td > 10) & (td < 12)]):.4f}, failed frames {np.mean(~np.isfinite(kernels).all(axis=(1, 2))) * 100:.0f} %'
    print(f'{label:40s}: star residual ppm day 0.5-1 {win(.5, 1):+6.0f}, 1-2 {win(1, 2):+6.0f}, 2-3 {win(2, 3):+6.0f}, 10-12 {win(10, 12):+6.0f}, 24-26 {win(24, 26):+6.0f} | SN early 8-h rms {e8:.2f}{ks}', flush=True)
eval_cube(flux_cube0, 'no kernel')
for name, (pix, w) in variants.items():
    d, k, b = match_kernels(images, tess.ref, pix, size=5, weights=w)
    eval_cube(d, name, k)
