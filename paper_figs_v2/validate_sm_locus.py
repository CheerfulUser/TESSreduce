"""SkyMapper SLR E(B-V) on held-out fields with the installed SMspline.txt, against SFD11 (and PS1 SLR where cached)."""
import os
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, Angle
from astroquery.ipac.irsa.irsa_dust import IrsaDust
from tessreduce.catalog_tools import _get_skymapper
from tessreduce.calibration_tools import Tonry_reduce
from slr_dust_check import fields

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'slr_check')

rows = []
targets = [(f'l{l}b{b}', ra, dec) for l, b, ra, dec in fields()] + [('sn2020yzo', 100.883958, -72.590369)]
for name, ra, dec in targets:
    c = SkyCoord(ra, dec, unit='deg')
    path = os.path.join(OUT, f'skymapper_{ra:.3f}_{dec:.3f}.csv')
    if not os.path.exists(path):
        _get_skymapper(c, Angle(60 * 21 + 60, 'arcsec')).to_csv(path, index=False)
    cat = pd.read_csv(path)
    ebv = float(np.atleast_1d(Tonry_reduce(cat, system='skymapper')[0])[0])
    sfd = float(IrsaDust.get_query_table(c, section='ebv')['ext SandF mean'][0])
    rows.append(dict(field=name, sfd11=sfd, ebv_sm_new=ebv))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df['diff'] = df.ebv_sm_new - df.sfd11
df.to_csv(os.path.join(OUT, 'sm_new_vs_sfd.csv'), index=False)
print(df.round(3).to_string())
print('median diff', round(float(df['diff'].median()), 3), 'scatter', round(float(1.4826 * np.median(np.abs(df['diff'] - df['diff'].median()))), 3))
