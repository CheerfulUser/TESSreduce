"""SN 2020kyx S25: test whether the orbit-2 step is an alignment problem after TESS re-acquires the field following
the downlink. Saves the per-frame alignment shifts, the full difference cube and the reference image, so the SN and
field-star residuals can be compared between orbits."""
import os
import numpy as np
import tessreduce as tr
from fausnaugh_retest import OUT, VEC

obs = tr.sn_lookup('2020kyx', time='disc')
o = next((o for o in obs if o[3]), obs[0])
tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC)
cy, cx = np.array(tess.flux.shape[1:]) // 2
np.savez(os.path.join(OUT, 'SN2020kyx_alignment.npz'), mjd=tess.mjd, shift=np.asarray(tess.shift, float),
         stamp=tess.flux[:, cy - 10:cy + 11, cx - 10:cx + 11], t_tr=np.asarray(tess.lc[0], float),
         f_tr=np.asarray(tess.lc[1], float), zp=tess.zp, ref_ind=tess.ref_ind, diff=tess.flux.astype(np.float32),
         ref=tess.ref, camera=tess.camera, ccd=tess.ccd)
print('shift shape', np.shape(tess.shift), 'flux shape', tess.flux.shape, 'camera', tess.camera, flush=True)
