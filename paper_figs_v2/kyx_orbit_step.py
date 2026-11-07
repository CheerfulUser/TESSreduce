"""SN 2020kyx S25: the TESSreduce light curve steps down in orbit 2 relative to ISIS and ZTF. Record which frames
the single reference stack uses, then rerun with a per-orbit reference (orbit_ref=True) to test whether the step
comes from subtracting orbit 2 against an orbit-1 reference."""
import os
import numpy as np
import tessreduce as tr
from fausnaugh_retest import OUT, VEC

obs = tr.sn_lookup('2020kyx', time='disc')
o = next((o for o in obs if o[3]), obs[0])
for orbit_ref in (False, True):
    tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0,
                         vector_path=VEC, orbit_ref=orbit_ref)
    print('orbit_ref', orbit_ref, 'ref_ind', tess.ref_ind, 'ref MJD %.3f' % tess.mjd[tess.ref_ind],
          'zp %.3f' % tess.zp, flush=True)
    np.savez(os.path.join(OUT, f'SN2020kyx_orbitref{int(orbit_ref)}.npz'), t_tr=np.asarray(tess.lc[0], float),
             f_tr=np.asarray(tess.lc[1], float), zp=tess.zp, ref_mjd=tess.mjd[tess.ref_ind])
