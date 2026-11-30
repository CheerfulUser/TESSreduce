"""Compare PS1 and SkyMapper stellar-locus E(B-V) with SFD11 on fields covered by both surveys."""
import os
import sys
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier
from astroquery.ipac.irsa.irsa_dust import IrsaDust
from tessreduce.catalog_tools import Get_Catalogue
from tessreduce.calibration_tools import Tonry_reduce

Vizier.TIMEOUT = 600
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'slr_check')
SHAPE = (1, 60, 60)  # ~20' radius cone, smaller than a full cutout to keep queries quick

# (l, b) chosen to span SFD reddening inside the PS1/SkyMapper overlap (-30 < dec < 0)
FIELDS = [(10, -70), (60, -50), (40, -35), (20, -25), (330, 40), (0, 30), (20, 20), (30, 12), (210, -20), (230, 15)]


def fields():
    out = []
    for l, b in FIELDS:
        c = SkyCoord(l=l, b=b, unit='deg', frame='galactic').icrs
        if -29 < c.dec.deg < -1:
            out.append((l, b, c.ra.deg, c.dec.deg))
    return out


def catalogue(ra, dec, system):
    path = os.path.join(OUT, f'{system}_{ra:.3f}_{dec:.3f}.csv')
    if not os.path.exists(path):
        Get_Catalogue(ra, dec, SHAPE, Catalog=system).to_csv(path, index=False)
    return pd.read_csv(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for l, b, ra, dec in fields():
        sfd = float(IrsaDust.get_query_table(SkyCoord(ra, dec, unit='deg'), section='ebv')['ext SandF mean'][0])
        row = dict(l=l, b=b, ra=ra, dec=dec, sfd11=sfd)
        for system in ['ps1', 'skymapper']:
            try:
                cat = catalogue(ra, dec, system)
                ebv, dat = Tonry_reduce(cat, system=system)
                row[f'ebv_{system}'] = float(np.atleast_1d(ebv)[0])
                row[f'n_{system}'] = int((dat['locus'] > 0).sum())
            except Exception as e:
                print(system, ra, dec, 'failed:', e)
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'slr_vs_sfd.csv'), index=False)
    print(df.round(3).to_string())


if __name__ == '__main__':
    main()
