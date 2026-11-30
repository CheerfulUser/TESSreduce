"""SN 2020kyx S25 reduced through the package with kernel_match=True (new delta-function matching); light curve
saved alongside the plain reduction for comparison with ISIS and ZTF."""
import os
import time
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tessreduce as tr
from fausnaugh_retest import OUT, VEC

obs = tr.sn_lookup('2020kyx', time='disc')
o = next((o for o in obs if o[3]), obs[0])
t1 = time.time()
tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC,
                     kernel_match=True)
print('reduction %.0f s, kernel sum median %.4f' % (time.time() - t1, np.nanmedian(tess.delta_kernel.sum((1, 2)))), flush=True)
np.savez(os.path.join(OUT, 'SN2020kyx_kernel.npz'), t_tr=np.asarray(tess.lc[0], float), f_tr=np.asarray(tess.lc[1], float),
         zp=tess.zp, sector=tess.sector)
