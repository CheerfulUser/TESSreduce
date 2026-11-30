"""SN 2020fqv: why is the v2 pre-explosion baseline drifting? Offline Gaia (ESA archive) so Vizier is not needed.

Each variant is a full reduction (calibration off) of the local Sector 23 TPF; the pre-explosion window
is before MJD 58937. Reports baseline slope for aperture and scene photometry and the late-minus-early
residual at the SN position (sum and column/row dipole moments).
"""
import os
import sys
import numpy as np
import pandas as pd
import lightkurve as lk
import tessreduce as tr
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia

TPF = '/Users/rridden/Documents/work/data/tess/2020fqv.fits'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'fqv_variants')
CAT = os.path.join(OUT, 'gaia_fqv.csv')
PRE = 58937.0

VARIANTS = {
    'default': {},
    'default_bitmask': dict(quality_bitmask='default'),
    'no_align': dict(align=False),
    'difference_align': dict(shift_method='difference'),
}


def gaia_catalogue():
    if os.path.exists(CAT):
        return
    t = lk.read(TPF)
    Gaia.ROW_LIMIT = -1
    r = Gaia.cone_search_async(SkyCoord(t.ra, t.dec, unit='deg'), radius=(90 * 21 + 60) * u.arcsec,
                               columns=['ra', 'dec', 'phot_g_mean_mag', 'phot_rp_mean_mag']).get_results().to_pandas()
    r = r.rename(columns={'phot_g_mean_mag': 'Gmag', 'phot_rp_mean_mag': 'RPmag'})
    r[r.Gmag < 19].to_csv(CAT, index=False)


def summarise(name, r):
    t = r.mjd
    pre = (t < PRE) & (np.nansum(np.abs(r.flux), axis=(1, 2)) > 0)
    out = {'variant': name}
    for meth in ['aperture', 'scene']:
        lc, _ = r.diff_lc(phot_method=meth, plot=False)
        f = lc[1]
        ok = pre & np.isfinite(f)
        out[f'{meth}_slope'] = np.polyfit(t[ok], f[ok], 1)[0]
        out[f'{meth}_rms'] = np.std(f[ok] - np.polyval(np.polyfit(t[ok], f[ok], 1), t[ok]))
        np.save(os.path.join(OUT, f'{name}_{meth}_lc.npy'), lc)
    x, y = [int(np.round(float(np.ravel(v)[0]))) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    early = pre & (t < t[pre].min() + 2)
    late = pre & (t > PRE - 2)
    dm = (np.nanmedian(r.flux[late], 0) - np.nanmedian(r.flux[early], 0))[y - 3:y + 4, x - 3:x + 4]
    yy, xx = np.mgrid[-3:4, -3:4]
    out.update(res_sum3=dm[2:5, 2:5].sum(), dip_col=(dm * xx).sum(), dip_row=(dm * yy).sum(),
               shift_ptp_row=np.ptp(r.shift[pre, 0]), shift_ptp_col=np.ptp(r.shift[pre, 1]))
    np.save(os.path.join(OUT, f'{name}_resid.npy'), dm)
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    gaia_catalogue()
    rows = []
    for name in sys.argv[1:] or VARIANTS:
        r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, **VARIANTS[name])
        rows.append(summarise(name, r))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    print(df.round(3).to_string())
