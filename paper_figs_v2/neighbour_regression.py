"""Regression check of free scene-photometry neighbours on every paper target (offline Gaia from the ESA archive).

For each target: reduce with an offline Gaia catalogue (calibration off), then compare scene photometry
with and without neighbours: baseline rms, baseline slope and signal peak above baseline.
"""
import os
import sys
import numpy as np
import pandas as pd
import tessreduce as tr
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from pipeline_figs import BASELINE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'neighbour_regression')
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'


def gaia_csv(name, ra, dec):
    path = os.path.join(OUT, f'gaia_{name}.csv')
    if not os.path.exists(path):
        Gaia.ROW_LIMIT = -1
        r = Gaia.cone_search_async(SkyCoord(ra, dec, unit='deg'), radius=(90 * 21 + 60) * u.arcsec,
                                   columns=['ra', 'dec', 'phot_g_mean_mag', 'phot_bp_mean_mag',
                                            'phot_rp_mean_mag']).get_results().to_pandas()
        # BPmag is needed for the G_RP -> TESS colour correction in the calibration
        r = r.rename(columns={'phot_g_mean_mag': 'Gmag', 'phot_bp_mean_mag': 'BPmag', 'phot_rp_mean_mag': 'RPmag'})
        r[r.Gmag < 19.5].to_csv(path, index=False)
    return path


def stats(t, f, lo, hi):
    b = (t > lo) & (t < hi) & np.isfinite(f)
    p = np.polyfit(t[b], f[b], 1)
    return np.std(f[b] - np.polyval(p, t[b])), p[0], np.nanpercentile(f, 99.5) - np.nanmedian(f[b])


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name in sys.argv[1:] or BASELINE:
        d = np.load(os.path.join(HERE, 'data', name + '.npz'), allow_pickle=True)
        ra, dec, sector = float(d['ra']), float(d['dec']), int(d['sector'])
        kw = dict(quality_bitmask='default') if name == 'grb191016a' else {}
        r = tr.tessreduce(ra=ra, dec=dec, sector=sector, catalogue_path=gaia_csv(name, ra, dec), calibrate=False,
                          plot=False, verbose=0, vector_path=VEC, **kw)
        xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
        lo, hi = BASELINE[name]
        row = {'target': name}
        for lab, nb in [('off', False), ('on', True)]:
            f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed', neighbours=nb)
            row.update(dict(zip([f'rms_{lab}', f'slope_{lab}', f'peak_{lab}'], stats(r.mjd, f, lo, hi))))
            np.save(os.path.join(OUT, f'{name}_{lab}.npy'), np.array([r.mjd, f]))
        ncat = r._scene_neighbour_cat()
        row['n_neighbours'] = int(((np.abs(ncat.x - xf) <= 4.5) & (np.abs(ncat.y - yf) <= 4.5)).sum())
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    print(df.round(2).to_string())
