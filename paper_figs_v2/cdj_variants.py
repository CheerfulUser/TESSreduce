"""Rerun SN 2020cdj with single pipeline switches to find the source of the orbit-1 baseline drift."""
import os
import sys
import numpy as np
import tessreduce as tr

VARIANTS = {
    'default': {},
    'centroid_align': dict(shift_method='centroid'),
    'no_align': dict(align=False),
    'single_ref': dict(ref_type='single'),
    'smooth_motion': dict(smooth_motion=True),
}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'cdj_variants')

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
    for name in sys.argv[1:] or VARIANTS:
        tess = tr.tessreduce(obs_list=obs, plot=False, verbose=1, backend='loky', **VARIANTS[name])
        np.savez_compressed(os.path.join(OUT, f'{name}.npz'), lc=tess.lc, sky=tess.sky, shift=tess.shift,
                            zp=tess.zp, ref=tess.ref, mjd=tess.mjd, bkg_target=tess.bkg[:, 43:48, 43:48].sum(axis=(1, 2)))
        print(name, 'done', flush=True)
