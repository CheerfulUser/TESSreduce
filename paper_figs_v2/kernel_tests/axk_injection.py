"""SN 2020axk: TESS reads ~0.25 mag fainter than ATLAS o while field stars through the same photometry path match Gaia.
Injection test of flux loss in the difference imaging: a PRF-shaped source (packaged PRF, 9x9, normalised as in the
aperture correction) whose flux rises linearly from 0 to 2000 counts over the sector is added at the target before
the reference is made; recovered flux = (seeded light curve - unseeded light curve), with the same baseline removed,
compared with the injected flux. Repeated for centre-mask box sizes 3, 5, 7 and 9 pixels."""
import os
import io
import sys
import contextlib
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tessreduce as tr
from tessreduce import scene_photom as sp
from fausnaugh_retest import OUT, VEC

name = 'SN2020axk'
with contextlib.redirect_stdout(io.StringIO()):
    obs = tr.sn_lookup(name.replace('SN', ''), time='disc')
o = next((o for o in obs if o[3]), obs[0])
rows = []
for cm in (True, 5, 7, 9):
    kw = dict(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC, center_mask=cm)
    base = tr.tessreduce(**kw)
    t, f0 = base.lc[0].astype(float), base.lc[1].astype(float)
    xf, yf = [float(np.ravel(v)[0]) for v in base.wcs.all_world2pix(base.ra, base.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    col = int(np.clip(base.column - int(base.size // 2) + xi + 45, 45, 2090))
    row = int(np.clip(base.row - int(base.size // 2) + yi + 1, 1, 2040))
    prf = sp._prf_cache(base.camera, base.ccd, base.sector, col, row, base._prf_path)
    p = sp.prf_column(prf, 4.0, xf - xi, yf - yi, 9).reshape(9, 9)
    amp = 2000 * (t - t.min()) / np.ptp(t)
    seed = np.zeros_like(base.flux_raw)
    seed[:, yi - 4:yi + 5, xi - 4:xi + 5] = amp[:, None, None] * p[None]
    s = tr.tessreduce(reduce=False, **kw)
    with contextlib.redirect_stdout(io.StringIO()):
        s.reduce(test_seed=seed)
    f1 = s.lc[1].astype(float)
    rec = f1 - f0
    ok = np.isfinite(rec)
    A = np.column_stack([amp[ok], np.ones(ok.sum())])
    slope, off = np.linalg.lstsq(A, rec[ok], rcond=None)[0]
    rows.append(dict(center_mask=3 if cm is True else cm, recovered_fraction=slope, mag=-2.5 * np.log10(slope)))
    print('center_mask %s: recovered fraction %.3f (%+.3f mag)' % (rows[-1]['center_mask'], slope, rows[-1]['mag']), flush=True)
    np.savez(os.path.join(OUT, f'{name}_injection_cm{rows[-1]["center_mask"]}.npz'), t=t, amp=amp, rec=rec)
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'{name}_injection.csv'), index=False)
