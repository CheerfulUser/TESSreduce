"""Zeropoint of the Gaia and PS1/SkyMapper calibration pathways for the paper's example fields (SN 2020cdj,
SN 2020fqv, SN 2020yzo), each calibrated on the same reduction, so the two pathways are compared on the same
reference image. Writes data/zp_pathways.csv."""
import os
import io
import contextlib
import numpy as np
import pandas as pd
import tessreduce as tr

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
TARGETS = {'sn2020cdj': dict(sn='sn2020cdj', time='max'), 'sn2020yzo': dict(sn='sn2020yzo'),
           'sn2020fqv': dict(tpf='/Users/rridden/Documents/work/data/tess/2020fqv.fits')}
rows = []
for name, t in TARGETS.items():
    kw = dict(plot=False, verbose=0, vector_path=VEC, create_lc=False)
    if 'tpf' in t:
        tess = tr.tessreduce(tpf=t['tpf'], **kw)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            obs = tr.sn_lookup(t['sn'], time=t.get('time', 'disc'))
        tess = tr.tessreduce(obs_list=obs, **kw)
    row = dict(name=name, sector=tess.sector, camera=tess.camera, ccd=tess.ccd, dec=tess.dec)
    for cat in ('gaia', 'ps1'):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tess.field_calibrate_scene(catalog=cat)
            row[f'zp_{cat}'], row[f'zp_e_{cat}'] = float(tess.zp), float(tess.zp_e)
            row[f'n_{cat}'] = int(len(tess.cat)) if getattr(tess, 'cat', None) is not None else np.nan
        except Exception as err:
            row[f'zp_{cat}'] = np.nan
            print(name, cat, 'failed:', str(err).splitlines()[0][:150], flush=True)
    rows.append(row)
    print(row, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'zp_pathways.csv'), index=False)
