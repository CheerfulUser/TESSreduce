"""SN 2020axk: TESS reads ~0.25 mag fainter than ATLAS o although the SN has g-r ~ 0. Test the SN photometry path on
stars: isolated Gaia stars in the cutout are measured with diff_lc(diff=False) (3x3 aperture, sky annulus, PRF
aperture correction, the reduction's zero point) and compared with their Gaia-predicted TESS AB magnitude. A median
offset here means the SN path and the zero point disagree; none means the offset is specific to the SN."""
import os
import io
import sys
import contextlib
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, Angle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tessreduce as tr
from tessreduce.catalog_tools import _query_gaia
from tessreduce.field_calibration import gaia_tess_mag
from fausnaugh_retest import OUT, VEC

name = sys.argv[1] if len(sys.argv) > 1 else 'SN2020axk'
obs = tr.sn_lookup(name.replace('SN', ''), time='disc')
o = next((o for o in obs if o[3]), obs[0])
tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC)
print('zp %.3f +/- %.3f' % (tess.zp, tess.zp_e), flush=True)
g = _query_gaia(SkyCoord(tess.ra, tess.dec, unit='deg'), Angle(90 * 21 + 60, 'arcsec'))
g = g[np.isfinite(g.RPmag) & np.isfinite(g.BPmag)].copy()
g['tmag'] = gaia_tess_mag(g.RPmag.values, g.BPmag.values)
x, y = tess.wcs.all_world2pix(g.RA_ICRS.values, g.DE_ICRS.values, 0)
g['x'], g['y'] = x, y
ny, nx = tess.ref.shape
inside = (g.x > 12) & (g.x < nx - 13) & (g.y > 12) & (g.y < ny - 13)
cand = g[inside & (g.tmag > 10.5) & (g.tmag < 14)]
rows = []
for _, s in cand.iterrows():
    # isolated: no other Gaia source within 3 px brighter than tmag + 4, and none brighter than the star within 12 px
    dist = np.hypot(g.x - s.x, g.y - s.y)
    others = g[(dist > 0.01)]
    dd = dist[dist > 0.01]
    if ((dd < 3) & (others.RPmag < s.RPmag + 4)).any() or ((dd < 12) & (others.RPmag < s.RPmag)).any():
        continue
    with contextlib.redirect_stdout(io.StringIO()):
        lc, sky = tess.diff_lc(ra=s.RA_ICRS, dec=s.DE_ICRS, diff=False, plot=False)
    f = np.nanmedian(lc[1])
    if f > 0:
        rows.append(dict(source=s.Source, tmag=s.tmag, bp_rp=s.BPmag - s.RPmag, x=s.x, y=s.y,
                         measured=-2.5 * np.log10(f) + tess.zp))
r = pd.DataFrame(rows)
r['diff'] = r.measured - r.tmag
r.to_csv(os.path.join(OUT, f'{name}_star_photometry.csv'), index=False)
print('stars %d: measured - Gaia TESS mag median %+.3f, 16-84%% [%+.3f, %+.3f]' % (
    len(r), r['diff'].median(), *np.percentile(r['diff'], [16, 84])), flush=True)
