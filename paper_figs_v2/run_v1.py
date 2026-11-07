"""Reduce the paper targets with TESSreduce as of the v1 paper (commit a6f3c39, 2021-11-04).

Run with the 2021-era environment and the v1 worktree on the path:
  PYTHONPATH=/Users/rridden/Documents/work/code/tess/tessreduce_v1_a6f3c39 \
  /Users/rridden/Documents/work/code/tess/tessreduce_v1_env/bin/python run_v1.py <name> [nocal]
'nocal' skips the field calibration (the only v1 step that queries Vizier); the light curve stays in e/s.
Parallel processing is off: the 2021 joblib/multiprocessing stack hangs in the background stage.
Coordinates and sectors are taken from the v2 products so both versions reduce the same cutout.
"""
import os
import sys
import time
import numpy as np
import tessreduce as tr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(DATA, 'v1')
TPF = {'sn2020fqv': '/Users/rridden/Documents/work/data/tess/2020fqv.fits'}
# TESScut cutouts saved with the current lightkurve: the 2021 lightkurve cannot query today's TESScut API
for _n in ('sn2020cdj', 'sn2020adw', 'sn2020yzo'):
    if os.path.exists(os.path.join(DATA, 'v1_tpf', f'{_n}.fits')):
        TPF[_n] = os.path.join(DATA, 'v1_tpf', f'{_n}.fits')
# offline Gaia (DR3, ESA archive) for the v1 source mask when Vizier is unreachable
GAIA_CSV = {'sn2020fqv': os.path.join(DATA, 'fqv_variants', 'gaia_fqv.csv')}
for _n in ('sn2020cdj', 'sn2020adw', 'sn2020yzo', 'grb191016a'):
    GAIA_CSV[_n] = os.path.join(DATA, 'neighbour_regression', f'gaia_{_n}.csv')
# offline PS1 DR2 mean photometry (MAST API, r < 20) for the v1 source mask
PS1_CSV = {'sn2020fqv': os.path.join(DATA, 'fqv_variants', 'ps1_fqv.csv')}
PS1_COLS = {'raMean': 'RAJ2000', 'decMean': 'DEJ2000', 'gMeanPSFMag': 'gmag', 'rMeanPSFMag': 'rmag',
            'iMeanPSFMag': 'imag', 'zMeanPSFMag': 'zmag', 'yMeanPSFMag': 'ymag'}


def ps1_csv(name, ra, dec):
    """PS1 DR2 mean photometry over the v1 query radius (90 px x 21 arcsec) from the MAST catalogs API."""
    import io
    import urllib.request
    import pandas as pd
    path = PS1_CSV.get(name, os.path.join(DATA, 'neighbour_regression', f'ps1_{name}.csv'))
    if not os.path.exists(path):
        url = ('https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv?ra=%.7f&dec=%.7f&radius=0.525'
               '&rMeanPSFMag.gt=0&rMeanPSFMag.lt=20&pagesize=100000&columns=%%5B%s%%5D' % (ra, dec, ','.join(PS1_COLS)))
        raw = pd.read_csv(io.StringIO(urllib.request.urlopen(url, timeout=600).read().decode()))
        raw = raw[list(PS1_COLS)].rename(columns=PS1_COLS).apply(pd.to_numeric, errors='coerce').replace(-999.0, np.nan)
        raw.to_csv(path, index=False)
    return path


def offline_gaia(name, ra, dec):
    """Serve v1's Gaia and PS1 queries from local catalogues, in the Vizier column names v1 reads."""
    import pandas as pd
    from tessreduce import catalog_tools as ct
    local = {'gaia': pd.read_csv(GAIA_CSV[name]).rename(columns={'ra': 'RA_ICRS', 'dec': 'DE_ICRS'}),
             'ps1': pd.read_csv(ps1_csv(name, ra, dec)) if dec > -30 else None}
    original = ct.Get_Catalogue

    def get_catalogue(tpf, Catalog='gaia'):
        return local[Catalog].copy() if local.get(Catalog) is not None else original(tpf, Catalog=Catalog)
    ct.Get_Catalogue = get_catalogue

if __name__ == '__main__':
    name = sys.argv[1]
    cal = 'nocal' not in sys.argv[2:]
    v2 = np.load(os.path.join(DATA, name + '.npz'), allow_pickle=True)
    if not cal and name in GAIA_CSV:
        offline_gaia(name, float(v2['ra']), float(v2['dec']))
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    if name in TPF:
        tess = tr.tessreduce(tpf=TPF[name], reduce=True, plot=False, calibrate=cal, parallel=False)
    else:
        tess = tr.tessreduce(ra=float(v2['ra']), dec=float(v2['dec']), sector=int(v2['sector']), reduce=True, plot=False, calibrate=cal, parallel=False)
    np.savez_compressed(os.path.join(OUT, name + '.npz'), lc=np.asarray(tess.lc, dtype=float), shift=np.asarray(tess.shift, dtype=float),
                        zp=float(tess.zp) if tess.zp is not None else np.nan, runtime=time.time() - t0)
    print('%s: v1 zp=%s runtime %.0fs' % (name, tess.zp, time.time() - t0))
