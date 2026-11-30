"""SN 2020cdj: does scene photometry (PRF + PRF derivatives + polynomial background) remove the orbit-1 drift?"""
import os
from types import SimpleNamespace
import numpy as np
import tessreduce as tr
from cdj_alignment_test import drift, OUT

obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
r = tr.tessreduce(obs_list=obs, plot=False, verbose=0)
# scene_photometry still reads the released tpf object; supply the attributes it needs
r.tpf = SimpleNamespace(column=r.column, row=r.row, camera=r.camera, ccd=r.ccd, sector=r.sector)
for name, kw in [('scene_with_derivs', dict(include_psf_derivatives=True)), ('scene_no_derivs', dict(include_psf_derivatives=False))]:
    f, e = r.scene_photometry(45, 45, snap='fixed', neighbours=False, **kw)
    lc = np.array([r.mjd, f, e])
    np.savez(os.path.join(OUT, f'{name}.npz'), lc=lc)
    s, step = drift(lc)
    print(f'{name:18s} orbit-1 slope {s:+.3f} cts/d, step {step:+.2f}', flush=True)
s, step = drift(r.lc)
print(f'{"aperture":18s} orbit-1 slope {s:+.3f} cts/d, step {step:+.2f}')
