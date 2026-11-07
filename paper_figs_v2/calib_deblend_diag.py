"""Why do unbounded deblended calibration fits all fail? Neighbour counts and fit outcomes on the 90x90 cutout."""
import numpy as np
import tessreduce as tr
from tessreduce import field_calibration as fc
from tessreduce.catalog_tools import _query_gaia
from astropy.coordinates import SkyCoord, Angle

r = tr.tessreduce(tpf='data/benchmark/tpf/toi519_s7_90.fits', plot=False, verbose=0, calibrate=False,
                  vector_path='/Users/rridden/Documents/work/data/tess/TESSVectors', quality_bitmask='default')
t = _query_gaia(SkyCoord(r.ra, r.dec, unit='deg'), Angle(90 * 21 + 60, 'arcsec'))
t = t[np.isfinite(t.Gmag) & (t.Gmag < 19) & np.isfinite(t.RPmag)].reset_index(drop=True)
mag = t.RPmag.values + fc.GAIA_RP_AB_OFFSET
x, y = r.wcs.all_world2pix(t.RA_ICRS.values, t.DE_ICRS.values, 0)
ref = np.asarray(r.ref, float)
cal = np.where((mag > 11) & (mag < 15.5) & (x > 5) & (x < 85) & (y > 5) & (y < 85))[0]
print(len(cal), 'calibration candidates')
for rad_lab, sel in (('within 9 px (current)', lambda i: np.hypot(x - x[i], y - y[i]) < 9),
                     ('inside stamp +1 px', lambda i: (np.abs(x - x[i]) <= 5) & (np.abs(y - y[i]) <= 5))):
    n_nb, ok, rel = [], 0, []
    for i in cal:
        s = sel(i) & (np.arange(len(x)) != i)
        prf = r._prf_cache(x[i], y[i]) if hasattr(r, '_prf_cache') else None
        col = int(np.clip(r.column - r.size // 2 + x[i] + 45, 45, 2090)); row = int(np.clip(r.row - r.size // 2 + y[i] + 1, 1, 2040))
        prf = fc.sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
        try:
            f, e = fc._fit_star(ref, prf, x[i], y[i], 9, 2, neighbour_xy=list(zip(x[s], y[s])) or None)
        except Exception as err:
            f, e = None, None
        n_nb.append(s.sum())
        if f is not None and f > 0:
            ok += 1
            rel.append(e / f)
    print('%-22s median neighbours %d (max %d); positive fits %d/%d; median e/f %.3f' % (
        rad_lab, np.median(n_nb), np.max(n_nb), ok, len(cal), np.median(rel) if rel else np.nan), flush=True)
