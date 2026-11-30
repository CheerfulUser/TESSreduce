"""SN 2020kyx S25: TESSreduce is ~2 counts per pixel low in orbit 2 relative to ATLAS o, while ISIS is not. Save the
background model, raw aligned flux and difference stamps around the SN, the sky-annulus series, and the
reference, to test whether the background is over-subtracted at the SN in orbit 2."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tessreduce as tr
from fausnaugh_retest import OUT, VEC

obs = tr.sn_lookup('2020kyx', time='disc')
o = next((o for o in obs if o[3]), obs[0])
tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC)
cy, cx = np.array(tess.flux.shape[1:]) // 2
sl = (slice(None), slice(cy - 15, cy + 16), slice(cx - 15, cx + 16))
np.savez(os.path.join(OUT, 'SN2020kyx_background.npz'), mjd=tess.mjd, bkg=tess.bkg[sl], bkg_orig=tess.bkg_orig[sl],
         diff=tess.flux[sl], aligned=tess._flux_aligned[sl], ref=tess.ref[sl[1:]], mask=tess.mask[sl[1:]],
         sky=np.asarray(tess.sky, float), lc=np.asarray(tess.lc, float), zp=tess.zp)
print('saved', flush=True)
