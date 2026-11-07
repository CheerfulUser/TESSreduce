"""SN 2020cdj: disable one pass-2 background stage at a time (monkeypatched here, package untouched)."""
import os
import sys
import numpy as np
import tessreduce as tr
import tessreduce.tessreduce  # noqa: F401  (registers the submodule)
trm = sys.modules['tessreduce.tessreduce']  # tessreduce.tessreduce is the class, not the module
import tessreduce.adaptive_background as ab
from cdj_alignment_test import drift, OUT

STAGES = ['final_bkg2d', 'anomaly_fix', 'blend', 'temporal_smooth']


def patch(stage):
    if stage == 'final_bkg2d':
        trm.parallel_background2d = lambda cube, **kw: np.zeros_like(cube)
    elif stage == 'anomaly_fix':
        trm.fix_background_anomalies = lambda bkg, mask, **kw: (bkg, None, np.zeros(bkg.shape, bool))
    elif stage == 'blend':
        trm.blend_dynamic_background = lambda bkg_new, bkg_prev, flux, **kw: np.array(bkg_new)
    elif stage == 'temporal_smooth':
        ab.AdaptiveBackground.smooth = lambda self, **kw: setattr(self, 'smoothed', self.data) or self


if __name__ == '__main__':
    stage = sys.argv[1]
    patch(stage)
    obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
    r = tr.tessreduce(obs_list=obs, plot=False, verbose=0)
    np.savez_compressed(os.path.join(OUT, f'bkg_{stage}.npz'), lc=r.lc, sky=r.sky)
    s, step = drift(r.lc)
    print(f'no {stage:16s} orbit-1 slope {s:+.3f} cts/d, step {step:+.2f}', flush=True)
