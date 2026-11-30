"""SN 2020ftl pre-explosion red noise: per-frame vs 8-h scatter at the SN and at empty positions, correlation of the
SN's early light curve with the local background model and the sky level, and the bkg_leak correction."""
import sys, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from fausnaugh_retest import bin8, VEC
from eval_reduction import empty_positions, robust_std
import tessreduce as tr
with contextlib.redirect_stdout(io.StringIO()):
    obs = tr.sn_lookup('2020ftl', time='disc')
o = next((o for o in obs if o[3]), obs[0])
tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC)
t = np.asarray(tess.mjd, float); early = t < t.min() + 2
x, y = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]; xi, yi = int(round(x)), int(round(y))
def red(tt, ff):
    ok = np.isfinite(ff); tb, fb = bin8(tt[ok], ff[ok]); return np.nanstd(ff[ok]), np.std(fb - np.mean(fb)), np.nanstd(ff[ok]) / np.sqrt(16)
f = np.asarray(tess.lc[1], float)
pf, b8, white = red(t[early], f[early]); print(f'SN position, pre-explosion: per-frame {pf:.2f}, 8-h {b8:.2f} (white expectation {white:.2f}) -> red-noise factor {b8 / white:.1f}')
lb = tess.bkg[:, yi - 2:yi + 3, xi - 2:xi + 3].sum(axis=(1, 2)); sky = np.nanmedian(tess.bkg, axis=(1, 2))
ok = early & np.isfinite(f)
tb, fb = bin8(t[ok], f[ok]); _, lbb = bin8(t[ok], lb[ok]); _, skb = bin8(t[ok], sky[ok])
print(f'   corr(8-h SN flux, local background model under the SN) = {np.corrcoef(fb, lbb)[0, 1]:+.2f}; corr with sky level = {np.corrcoef(fb, skb)[0, 1]:+.2f}; sky range early {sky[early].min():.0f}-{sky[early].max():.0f}, whole sector {sky.min():.0f}-{sky.max():.0f}')
lc2, _ = tess.diff_lc(diff=True, bkg_leak=True, plot=False); f2 = np.asarray(lc2[1], float)
pf2, b82, w2 = red(t[early], f2[early]); print(f'   with bkg_leak=True: per-frame {pf2:.2f}, 8-h {b82:.2f} -> red-noise factor {b82 / w2:.1f}')
gaia = pd.read_csv(tess._catalogue_path) if tess._catalogue_path else None
if gaia is None:
    from neighbour_regression import gaia_csv
    tess._catalogue_path = gaia_csv('ftl', float(tess.ra), float(tess.dec)); gaia = pd.read_csv(tess._catalogue_path)
pos = empty_positions(tess, gaia)[:40]; facs, pfs = [], []
for px, py in pos:
    fe, _ = tess.scene_photometry(px, py, diff=True, snap='fixed', neighbours=False, bkg_poly_order=1); fe = np.asarray(fe, float)
    a, b, w = red(t[early], fe[early]); facs.append(b / w); pfs.append(a)
print(f'   empty positions ({len(pos)}), pre-explosion window: per-frame scatter median {np.median(pfs):.2f}, red-noise factor median {np.median(facs):.1f} (IQR {np.percentile(facs, 25):.1f}-{np.percentile(facs, 75):.1f})')
mask = np.asarray(tess.mask); m2 = mask[0] if mask.ndim == 3 else mask
print(f'   target pixel mask bits: {int(m2[yi, xi])} (1 catalogue, 2 saturated, 4 strap, 8 data-driven); masked pixels within 3 px: {int(((m2[yi-3:yi+4, xi-3:xi+4] & 9) > 0).sum())} of 49')
