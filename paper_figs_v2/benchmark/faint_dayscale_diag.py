"""Why do faint stars wander by percent over days in high-background fields (s67_south: 4 % rms at T 14-15.5)?

For the faint stars with the largest day-scale rms: the weighted scene flux, the local pass-2 background model under
the star (3x3 sum, aligned frame), a 3x3 aperture on the raw frames with a local annulus, the sky level, the nearest
bright neighbour, and the correlations of the star's slow flux with each. A slow flux that mirrors the local
background model is background leakage; one that mirrors a bright neighbour's curve is blending.

usage: python3 -u faint_dayscale_diag.py <label> <variant>
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from fields import FIELDS  # noqa: E402
from eval_reduction import VEC  # noqa: E402
from e12_pipeline_scaling import aperture  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

label, variant = sys.argv[1:3]
z = np.load(os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant, 'lcs.npz'))
tess = tr.tessreduce(tpf=FIELDS[label]['tpf'], plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
tess.reduce()
t = np.asarray(tess.mjd, float)
dt = np.nanmedian(np.diff(t))
w = max(int(round(0.5 / dt)) | 1, 3)
bkg = np.asarray(tess.bkg, float)
sky = np.nanmedian(bkg, axis=(1, 2))
S = np.asarray(tess.shift, float)
S[~np.isfinite(S)] = 0
raw = np.asarray(tess.flux_raw, float) / np.asarray(tess.qe, float)
bkg_back = np.array([nd_shift(np.nan_to_num(bkg[i]), [-S[i, 0], -S[i, 1]], mode='nearest', order=3) for i in range(len(t))])
sub = raw - bkg_back
gaia = pd.read_csv(tess._catalogue_path)
gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
gmag = gaia['RPmag'].values + 0.3561


def slow(f):
    ok = np.isfinite(f)
    out = np.full_like(f, np.nan)
    out[ok] = median_filter(f[ok], size=w, mode='nearest')
    return out


F, mag, X, Y = z['flux'].astype(float), z['mag'], z['x'], z['y']
rms = np.array([np.nanstd(slow(f / np.nanmedian(f))) if np.isfinite(f).sum() > 100 else np.nan for f in F])
faint = np.flatnonzero((mag > 13.5) & np.isfinite(rms))
pick = faint[np.argsort(rms[faint])[::-1][:8]]
pick = np.r_[pick, faint[np.argsort(rms[faint])[:4]]]       # also the 4 most stable faint stars
print(f'{label}: sky level {np.nanmedian(sky):.0f} counts/px (range {np.nanmin(sky):.0f}-{np.nanmax(sky):.0f})')
print(' mag   x    y   slow_rms  |  corr(slow flux, local bkg model)  corr(slow, sky)  corr(slow, 3x3 ap)  corr(slow, nearest bright star slow)  nearest bright: dist mag  |  local bkg slow rms (counts) vs flux median')
for k in pick:
    x, y = X[k], Y[k]
    xi, yi = int(round(x)), int(round(y))
    f = F[k]
    sf = slow(f / np.nanmedian(f))
    lb = bkg[:, yi - 1:yi + 2, xi - 1:xi + 2].sum(axis=(1, 2))
    xr, yr = x - S[:, 1], y - S[:, 0]
    ap = np.array([aperture(sub[i:i + 1], xr[i], yr[i], 1)[0] for i in range(len(t))])
    sap = slow(ap / np.nanmedian(ap))
    d = np.hypot(gx - x, gy - y)
    bright = np.flatnonzero((d < 6) & (d > 0.5) & (gmag < mag[k] - 1))
    nb = bright[np.argmin(d[bright])] if len(bright) else None
    nb_txt = f'{d[nb]:.1f} {gmag[nb]:.1f}' if nb is not None else '-'
    cnb = np.nan
    if nb is not None:
        fn, _ = tess.diff_lc(diff=False, x=float(gx[nb]), y=float(gy[nb]), plot=False)
        snb = slow(np.asarray(fn[1], float) / np.nanmedian(fn[1]))
        ok = np.isfinite(sf) & np.isfinite(snb)
        cnb = np.corrcoef(sf[ok], snb[ok])[0, 1]
    ok = np.isfinite(sf)
    c_lb = np.corrcoef(sf[ok], slow(lb)[ok])[0, 1]
    c_sky = np.corrcoef(sf[ok], slow(sky)[ok])[0, 1]
    c_ap = np.corrcoef(sf[ok], sap[ok])[0, 1]
    print(f'{mag[k]:5.2f} {x:5.1f} {y:5.1f} {1e6 * rms[k]:8.0f}  |  {c_lb:+.2f}  {c_sky:+.2f}  {c_ap:+.2f}  {cnb:+.2f}   {nb_txt:>10s}  |  {np.nanstd(slow(lb)):6.2f} vs {np.nanmedian(f):7.0f}   (3x3 slow rms {1e6 * np.nanstd(sap):.0f} ppm)')
